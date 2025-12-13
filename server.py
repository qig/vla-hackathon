import http.server
import socketserver
import os
import json

PORT = 8000
DATA_DIR = "data"

if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

class RequestHandler(http.server.SimpleHTTPRequestHandler):
    def do_POST(self):
        if self.path == '/save':
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length)
            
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
        else:
            self.send_response(404)
            self.end_headers()

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.end_headers()

print(f"Server started at http://localhost:{PORT}")
print(f"Usage: Open index.html in browser, data will save to ./{DATA_DIR}/")

with socketserver.TCPServer(("", PORT), RequestHandler) as httpd:
    httpd.serve_forever()
