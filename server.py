import http.server
import socketserver
import os
import json
import numpy as np

PORT = 8000
DATA_DIR = "data"

if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

# VLA Model for inference
vla_model = None
device = None
model_info = {'loaded': False}
norm_stats = None
is_training = False
training_status = {'status': 'idle'}

def _torch_load_checkpoint(model_path, device):
    """
    Load a checkpoint in a way that's compatible with PyTorch 2.6+ defaults.

    - Prefer safe `weights_only=True` when available.
    - Fall back to `weights_only=False` for older/legacy checkpoints (trusted local files).
    """
    import torch
    try:
        return torch.load(model_path, map_location=device, weights_only=True)
    except TypeError:
        # Older torch that doesn't support weights_only.
        return torch.load(model_path, map_location=device)
    except Exception:
        # Legacy checkpoints may include pickled numpy objects; try unsafe load as fallback.
        try:
            return torch.load(model_path, map_location=device, weights_only=False)
        except TypeError:
            return torch.load(model_path, map_location=device)

def load_vla_model(model_path='vla_model_best.pth'):
    """Load the trained VLA model for inference"""
    global vla_model, device, model_info, norm_stats
    # Reset first so status endpoints are truthful on failure.
    vla_model = None
    device = None
    model_info = {'loaded': False, 'path': model_path}
    norm_stats = None
    try:
        import torch
        from train_vla import VLANetwork

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        if os.path.exists(model_path):
            checkpoint = _torch_load_checkpoint(model_path, device)
            vla_model = VLANetwork(state_dim=5, action_dim=3, hidden_dim=128)
            vla_model.load_state_dict(checkpoint['model_state_dict'])
            vla_model.to(device)
            vla_model.eval()
            print(f"VLA model loaded from {model_path}")
            if all(k in checkpoint for k in ['state_mean', 'state_std', 'action_mean', 'action_std']):
                norm_stats = {
                    'state_mean': np.asarray(checkpoint['state_mean'], dtype=np.float32),
                    'state_std': np.asarray(checkpoint['state_std'], dtype=np.float32),
                    'action_mean': np.asarray(checkpoint['action_mean'], dtype=np.float32),
                    'action_std': np.asarray(checkpoint['action_std'], dtype=np.float32),
                }
            else:
                norm_stats = None
            model_info = {
                'loaded': True,
                'path': model_path,
                'device': str(device),
                'epoch': checkpoint.get('epoch'),
                'val_loss': checkpoint.get('val_loss'),
                'normalized': norm_stats is not None,
            }
            return True
        else:
            msg = f"Model checkpoint not found at {model_path}"
            print(f"Warning: {msg}")
            model_info = {'loaded': False, 'path': model_path, 'error': msg}
            return False
    except ImportError as e:
        msg = f"Missing dependency while loading model: {e}"
        print(f"Warning: {msg}")
        model_info = {'loaded': False, 'path': model_path, 'error': msg}
        return False
    except Exception as e:
        msg = f"Unexpected error while loading model: {e}"
        print(f"Warning: {msg}")
        model_info = {'loaded': False, 'path': model_path, 'error': msg}
        return False

def predict_action(state):
    """Predict action given state using VLA model"""
    global vla_model, device, norm_stats
    if vla_model is None:
        return None

    import torch
    with torch.no_grad():
        state_arr = np.asarray(state, dtype=np.float32)
        if norm_stats is not None:
            state_arr = (state_arr - norm_stats['state_mean']) / norm_stats['state_std']
        state_tensor = torch.tensor(state_arr, dtype=torch.float32).unsqueeze(0).to(device)
        action = vla_model(state_tensor).cpu().numpy()[0].astype(np.float32)
        if norm_stats is not None:
            action = action * norm_stats['action_std'] + norm_stats['action_mean']
    return action.tolist()

class RequestHandler(http.server.SimpleHTTPRequestHandler):
    def do_POST(self):
        global is_training, training_status, vla_model, model_info

        content_length = int(self.headers['Content-Length'])
        post_data = self.rfile.read(content_length)

        if self.path == '/save':
            try:
                data = json.loads(post_data.decode('utf-8'))
                filename = data.get('filename', 'data.csv')
                content = data.get('content', '')
                folder = data.get('folder', '') # Optional subfolder

                # Sanitize folder path to prevent directory traversal
                folder = os.path.basename(folder)

                target_dir = os.path.join(DATA_DIR, folder)
                if not os.path.exists(target_dir):
                    os.makedirs(target_dir)

                filepath = os.path.join(target_dir, filename)

                # Avoid overwriting by appending counter if needed
                base, ext = os.path.splitext(filepath)
                counter = 1
                while os.path.exists(filepath):
                    filepath = f"{base}_{counter}{ext}"
                    counter += 1

                with open(filepath, 'w') as f:
                    f.write(content)

                print(f"Saved: {filepath}")

                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.send_header('Access-Control-Allow-Origin', '*') # CORS
                self.end_headers()
                self.wfile.write(json.dumps({'status': 'success', 'path': filepath}).encode('utf-8'))

            except Exception as e:
                print(f"Error: {e}")
                self.send_response(500)
                self.end_headers()

        elif self.path == '/predict':
            # VLA model inference endpoint
            try:
                data = json.loads(post_data.decode('utf-8'))
                state = data.get('state', [])  # [q1, q2, q3, goalX, goalY]

                if vla_model is None:
                    self.send_response(503)
                    self.send_header('Content-type', 'application/json')
                    self.send_header('Access-Control-Allow-Origin', '*')
                    self.end_headers()
                    self.wfile.write(json.dumps({'error': 'Model not loaded'}).encode('utf-8'))
                    return

                action = predict_action(state)

                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(json.dumps({'action': action}).encode('utf-8'))

            except Exception as e:
                print(f"Prediction error: {e}")
                self.send_response(500)
                self.send_header('Content-type', 'application/json')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(json.dumps({'error': str(e)}).encode('utf-8'))

        elif self.path == '/model_status':
            # Check if model is loaded
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(json.dumps({
                'loaded': vla_model is not None and model_info.get('loaded', False),
                'device': str(device) if device else None,
                'model': model_info,
                'training': is_training,
                'training_status': training_status
            }).encode('utf-8'))

        elif self.path == '/retrain':
            # Retrain the model with new data
            if is_training:
                self.send_response(409)  # Conflict
                self.send_header('Content-type', 'application/json')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(json.dumps({
                    'error': 'Training already in progress',
                    'status': training_status
                }).encode('utf-8'))
                return

            try:
                data = json.loads(post_data.decode('utf-8'))
                num_epochs = data.get('epochs', 100)
                task_prefix = data.get('task_prefix', 'Reach')

                # Start training in a separate thread
                import threading
                from train_vla import train_model

                def training_callback(epoch, total, train_loss, val_loss):
                    global training_status
                    training_status = {
                        'status': 'training',
                        'epoch': epoch,
                        'total_epochs': total,
                        'train_loss': float(train_loss),
                        'val_loss': float(val_loss)
                    }

                def run_training():
                    global is_training, training_status, vla_model
                    try:
                        result = train_model(
                            data_dir=DATA_DIR,
                            task_prefix=task_prefix,
                            num_epochs=num_epochs,
                            callback=training_callback
                        )

                        if result['success']:
                            reloaded = load_vla_model()
                            training_status = {
                                'status': 'complete',
                                'success': True,
                                'num_files': result['num_files'],
                                'num_samples': result['num_samples'],
                                'best_val_loss': result['best_val_loss'],
                                'reloaded': bool(reloaded),
                                'model': model_info,
                            }
                        else:
                            training_status = {
                                'status': 'failed',
                                'error': result['error']
                            }
                    except Exception as e:
                        training_status = {
                            'status': 'failed',
                            'error': str(e)
                        }
                    finally:
                        is_training = False

                # Flip status immediately so the UI can show "training" right away.
                is_training = True
                training_status = {'status': 'starting'}
                thread = threading.Thread(target=run_training)
                thread.start()

                self.send_response(202)  # Accepted
                self.send_header('Content-type', 'application/json')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(json.dumps({
                    'message': 'Training started',
                    'epochs': num_epochs,
                    'task_prefix': task_prefix
                }).encode('utf-8'))

            except Exception as e:
                print(f"Retrain error: {e}")
                self.send_response(500)
                self.send_header('Content-type', 'application/json')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(json.dumps({'error': str(e)}).encode('utf-8'))

        elif self.path == '/data_info':
            # Get info about available training data
            import glob
            try:
                data = json.loads(post_data.decode('utf-8'))
                task_prefix = data.get('task_prefix', 'Reach')

                pattern = os.path.join(DATA_DIR, f'{task_prefix}_*.csv')
                csv_files = glob.glob(pattern)

                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(json.dumps({
                    'num_files': len(csv_files),
                    'files': [os.path.basename(f) for f in csv_files[-10:]]  # Last 10 files
                }).encode('utf-8'))
            except Exception as e:
                self.send_response(500)
                self.send_header('Content-type', 'application/json')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(json.dumps({'error': str(e)}).encode('utf-8'))

        else:
            self.send_response(404)
            self.end_headers()

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.end_headers()

# Load VLA model on startup
print("Loading VLA model...")
model_loaded = load_vla_model()

print(f"\nServer started at http://localhost:{PORT}")
print(f"Data collection: Open index.html in browser, data saves to ./{DATA_DIR}/")
print(f"VLA simulation: Open simulate.html in browser")
print(f"VLA model: {'Loaded' if model_loaded else 'Not loaded (train first with train_vla.py)'}")

class ThreadingTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    daemon_threads = True
    allow_reuse_address = True

with ThreadingTCPServer(("", PORT), RequestHandler) as httpd:
    httpd.serve_forever()
