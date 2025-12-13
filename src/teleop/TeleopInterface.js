/**
 * TeleopInterface.js
 * 2D Robot Arm Controller with MediaPipe Hand Tracking
 * 
 * Features:
 * - MediaPipe hand landmark detection
 * - 2-link inverse kinematics solver
 * - 10Hz data logging for VLA training
 * - Mirror-corrected coordinate mapping
 */

// ============================================
// ROBOT ARM CONFIGURATION
// ============================================
const robotArm = {
    L1: 150,        // Link 1 length (pixels)
    L2: 120,        // Link 2 length (pixels)
    baseX: 640,     // Base X position (center of 1280px canvas)
    baseY: 650,     // Base Y position (near bottom)
    joint1: Math.PI / 4,  // Shoulder angle (radians)
    joint2: Math.PI / 4,  // Elbow angle (radians)
    prevJoint1: 0,
    prevJoint2: 0
};

// ============================================
// STATE MANAGEMENT
// ============================================
let targetPos = { x: 0.5, y: 0.5 };  // Normalized [0,1]
let dataLog = [];
let isRecording = false;
let currentInstruction = "idle";
let loggingInterval = null;
let handDetected = false;

// ============================================
// DOM ELEMENTS
// ============================================
const videoElement = document.getElementById('input_video');
const canvasElement = document.getElementById('output_canvas');
const canvasCtx = canvasElement.getContext('2d');
const startBtn = document.getElementById('start-btn');
const recordBtn = document.getElementById('record-btn');
const exportBtn = document.getElementById('export-btn');
const loadingDiv = document.getElementById('loading');
const instructionInput = document.getElementById('instruction-input');

// Status elements
const trackingStatus = document.getElementById('tracking-status');
const recordingStatus = document.getElementById('recording-status');

// Data display elements
const joint1Display = document.getElementById('joint1-display');
const joint2Display = document.getElementById('joint2-display');
const targetXDisplay = document.getElementById('target-x-display');
const targetYDisplay = document.getElementById('target-y-display');
const logCountDisplay = document.getElementById('log-count');

// ============================================
// INVERSE KINEMATICS SOLVER
// ============================================
function solveIK(targetX, targetY) {
    const dx = targetX - robotArm.baseX;
    const dy = robotArm.baseY - targetY;  // Flip Y (canvas Y is inverted)
    let dist = Math.hypot(dx, dy);
    
    // Clamp to reachable workspace
    const maxReach = robotArm.L1 + robotArm.L2 - 1;
    const minReach = Math.abs(robotArm.L1 - robotArm.L2) + 1;
    dist = Math.max(minReach, Math.min(maxReach, dist));
    
    // Law of cosines for elbow angle
    const cosElbow = (robotArm.L1 ** 2 + robotArm.L2 ** 2 - dist ** 2) 
                     / (2 * robotArm.L1 * robotArm.L2);
    const clampedCosElbow = Math.max(-1, Math.min(1, cosElbow));
    robotArm.joint2 = Math.PI - Math.acos(clampedCosElbow);  // Elbow-up configuration
    
    // Shoulder angle using atan2 and offset
    const atan2Angle = Math.atan2(dy, dx);
    const cosOffset = (robotArm.L1 ** 2 + dist ** 2 - robotArm.L2 ** 2)
                      / (2 * robotArm.L1 * dist);
    const clampedCosOffset = Math.max(-1, Math.min(1, cosOffset));
    robotArm.joint1 = atan2Angle - Math.acos(clampedCosOffset);
}

// ============================================
// COORDINATE MAPPING (MIRROR-CORRECTED)
// ============================================
function mapFingerToTarget(landmarks) {
    const indexTip = landmarks[8];  // Landmark 8 = Index Finger Tip
    
    // Mirror correction: flip X axis so movement feels natural
    // When user moves hand right, robot moves right (not mirrored)
    targetPos.x = 1.0 - indexTip.x;
    targetPos.y = indexTip.y;
    
    // Scale to canvas coordinates
    const canvasX = targetPos.x * canvasElement.width;
    const canvasY = targetPos.y * canvasElement.height;
    
    // Solve IK for new target
    solveIK(canvasX, canvasY);
}

// ============================================
// DATA LOGGING (10Hz)
// ============================================
function logFrame() {
    if (!isRecording) return;
    
    const delta1 = robotArm.joint1 - robotArm.prevJoint1;
    const delta2 = robotArm.joint2 - robotArm.prevJoint2;
    
    dataLog.push({
        timestamp: Date.now(),
        state: [robotArm.joint1, robotArm.joint2],
        action: [delta1, delta2],
        target: [targetPos.x, targetPos.y],
        instruction: currentInstruction
    });
    
    // Update previous state
    robotArm.prevJoint1 = robotArm.joint1;
    robotArm.prevJoint2 = robotArm.joint2;
    
    // Update UI
    if (logCountDisplay) {
        logCountDisplay.textContent = dataLog.length;
    }
}

function startLogging() {
    if (loggingInterval) return;
    
    // Initialize previous state
    robotArm.prevJoint1 = robotArm.joint1;
    robotArm.prevJoint2 = robotArm.joint2;
    
    // Start 10Hz logging (100ms interval)
    loggingInterval = setInterval(logFrame, 100);
}

function stopLogging() {
    if (loggingInterval) {
        clearInterval(loggingInterval);
        loggingInterval = null;
    }
}

// ============================================
// VISUALIZATION
// ============================================
function drawRobotArm() {
    const ctx = canvasCtx;
    
    // Calculate joint positions using forward kinematics
    const shoulder = { x: robotArm.baseX, y: robotArm.baseY };
    
    const elbow = {
        x: shoulder.x + robotArm.L1 * Math.cos(robotArm.joint1),
        y: shoulder.y - robotArm.L1 * Math.sin(robotArm.joint1)  // Flip Y for canvas
    };
    
    const endEffector = {
        x: elbow.x + robotArm.L2 * Math.cos(robotArm.joint1 + robotArm.joint2 - Math.PI),
        y: elbow.y - robotArm.L2 * Math.sin(robotArm.joint1 + robotArm.joint2 - Math.PI)
    };
    
    // Draw base
    ctx.beginPath();
    ctx.arc(shoulder.x, shoulder.y, 20, 0, Math.PI * 2);
    ctx.fillStyle = '#2a2a4a';
    ctx.fill();
    ctx.strokeStyle = '#64ffda';
    ctx.lineWidth = 3;
    ctx.stroke();
    
    // Draw Link 1 (Shoulder to Elbow)
    ctx.beginPath();
    ctx.moveTo(shoulder.x, shoulder.y);
    ctx.lineTo(elbow.x, elbow.y);
    ctx.strokeStyle = '#64ffda';
    ctx.lineWidth = 12;
    ctx.lineCap = 'round';
    ctx.stroke();
    
    // Draw Link 1 inner
    ctx.beginPath();
    ctx.moveTo(shoulder.x, shoulder.y);
    ctx.lineTo(elbow.x, elbow.y);
    ctx.strokeStyle = '#0f0f1a';
    ctx.lineWidth = 6;
    ctx.stroke();
    
    // Draw elbow joint
    ctx.beginPath();
    ctx.arc(elbow.x, elbow.y, 14, 0, Math.PI * 2);
    ctx.fillStyle = '#64ffda';
    ctx.fill();
    ctx.beginPath();
    ctx.arc(elbow.x, elbow.y, 8, 0, Math.PI * 2);
    ctx.fillStyle = '#0f0f1a';
    ctx.fill();
    
    // Draw Link 2 (Elbow to End Effector)
    ctx.beginPath();
    ctx.moveTo(elbow.x, elbow.y);
    ctx.lineTo(endEffector.x, endEffector.y);
    ctx.strokeStyle = '#00bfa5';
    ctx.lineWidth = 10;
    ctx.lineCap = 'round';
    ctx.stroke();
    
    // Draw Link 2 inner
    ctx.beginPath();
    ctx.moveTo(elbow.x, elbow.y);
    ctx.lineTo(endEffector.x, endEffector.y);
    ctx.strokeStyle = '#0f0f1a';
    ctx.lineWidth = 4;
    ctx.stroke();
    
    // Draw end effector
    ctx.beginPath();
    ctx.arc(endEffector.x, endEffector.y, 12, 0, Math.PI * 2);
    ctx.fillStyle = isRecording ? '#ff5252' : '#64ffda';
    ctx.fill();
    ctx.shadowBlur = isRecording ? 20 : 10;
    ctx.shadowColor = isRecording ? '#ff5252' : '#64ffda';
    ctx.beginPath();
    ctx.arc(endEffector.x, endEffector.y, 6, 0, Math.PI * 2);
    ctx.fillStyle = '#fff';
    ctx.fill();
    ctx.shadowBlur = 0;
    
    // Draw target indicator (where the finger is pointing)
    if (handDetected) {
        const targetCanvasX = targetPos.x * canvasElement.width;
        const targetCanvasY = targetPos.y * canvasElement.height;
        
        ctx.beginPath();
        ctx.arc(targetCanvasX, targetCanvasY, 8, 0, Math.PI * 2);
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.6)';
        ctx.lineWidth = 2;
        ctx.setLineDash([4, 4]);
        ctx.stroke();
        ctx.setLineDash([]);
        
        // Crosshair
        ctx.beginPath();
        ctx.moveTo(targetCanvasX - 15, targetCanvasY);
        ctx.lineTo(targetCanvasX + 15, targetCanvasY);
        ctx.moveTo(targetCanvasX, targetCanvasY - 15);
        ctx.lineTo(targetCanvasX, targetCanvasY + 15);
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.4)';
        ctx.lineWidth = 1;
        ctx.stroke();
    }
}

function updateDataDisplays() {
    if (joint1Display) {
        joint1Display.textContent = (robotArm.joint1 * 180 / Math.PI).toFixed(1) + '°';
    }
    if (joint2Display) {
        joint2Display.textContent = (robotArm.joint2 * 180 / Math.PI).toFixed(1) + '°';
    }
    if (targetXDisplay) {
        targetXDisplay.textContent = targetPos.x.toFixed(3);
    }
    if (targetYDisplay) {
        targetYDisplay.textContent = targetPos.y.toFixed(3);
    }
}

// ============================================
// MEDIAPIPE RESULTS HANDLER
// ============================================
function onResults(results) {
    // Hide loading
    if (loadingDiv) {
        loadingDiv.style.display = 'none';
    }
    
    // Set canvas dimensions
    canvasElement.width = videoElement.videoWidth;
    canvasElement.height = videoElement.videoHeight;
    
    // Update robot arm base position based on canvas size
    robotArm.baseX = canvasElement.width / 2;
    robotArm.baseY = canvasElement.height - 70;
    
    const ctx = canvasCtx;
    ctx.save();
    ctx.clearRect(0, 0, canvasElement.width, canvasElement.height);
    
    // Draw dimmed video background
    ctx.globalAlpha = 0.3;
    ctx.drawImage(results.image, 0, 0, canvasElement.width, canvasElement.height);
    ctx.globalAlpha = 1.0;
    
    // Draw workspace boundary (reachable area)
    const maxReach = robotArm.L1 + robotArm.L2;
    ctx.beginPath();
    ctx.arc(robotArm.baseX, robotArm.baseY, maxReach, Math.PI, 0, false);
    ctx.strokeStyle = 'rgba(100, 255, 218, 0.15)';
    ctx.lineWidth = 2;
    ctx.setLineDash([10, 10]);
    ctx.stroke();
    ctx.setLineDash([]);
    
    // Process hand detection
    if (results.multiHandLandmarks && results.multiHandLandmarks.length > 0) {
        handDetected = true;
        
        // Update tracking status
        if (trackingStatus) {
            trackingStatus.textContent = 'Tracking';
            trackingStatus.className = 'teleop__status teleop__status--active';
        }
        
        // Use the first detected hand
        const landmarks = results.multiHandLandmarks[0];
        
        // Map finger tip to target
        mapFingerToTarget(landmarks);
        
        // Draw hand skeleton
        drawConnectors(ctx, landmarks, HAND_CONNECTIONS, {
            color: 'rgba(255, 255, 255, 0.4)',
            lineWidth: 1
        });
        
        // Highlight index finger
        const indexTip = landmarks[8];
        ctx.beginPath();
        ctx.arc(
            (1.0 - indexTip.x) * canvasElement.width,  // Mirror corrected
            indexTip.y * canvasElement.height,
            10, 0, Math.PI * 2
        );
        ctx.fillStyle = '#64ffda';
        ctx.fill();
        
    } else {
        handDetected = false;
        
        // Update tracking status
        if (trackingStatus) {
            trackingStatus.textContent = 'No Hand';
            trackingStatus.className = 'teleop__status teleop__status--inactive';
        }
    }
    
    // Draw robot arm
    drawRobotArm();
    
    // Update data displays
    updateDataDisplays();
    
    ctx.restore();
}

// ============================================
// EXPORT DATA
// ============================================
function exportData() {
    if (dataLog.length === 0) {
        alert('No data to export. Start recording first.');
        return;
    }
    
    const exportData = {
        metadata: {
            exportedAt: new Date().toISOString(),
            frameCount: dataLog.length,
            samplingRate: '10Hz',
            armConfig: {
                L1: robotArm.L1,
                L2: robotArm.L2
            }
        },
        frames: dataLog
    };
    
    const blob = new Blob([JSON.stringify(exportData, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `teleop_data_${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
}

// ============================================
// EVENT LISTENERS
// ============================================
startBtn.addEventListener('click', () => {
    startBtn.textContent = 'Tracking Active';
    startBtn.disabled = true;
    recordBtn.disabled = false;
});

recordBtn.addEventListener('click', () => {
    if (!isRecording) {
        // Start recording
        isRecording = true;
        currentInstruction = instructionInput.value || 'idle';
        dataLog = [];  // Reset log
        startLogging();
        
        recordBtn.textContent = 'Stop Recording';
        recordBtn.className = 'teleop__button teleop__button--danger';
        
        if (recordingStatus) {
            recordingStatus.textContent = 'Recording';
            recordingStatus.className = 'teleop__status teleop__status--recording';
        }
        
        exportBtn.disabled = true;
    } else {
        // Stop recording
        isRecording = false;
        stopLogging();
        
        recordBtn.textContent = 'Start Recording';
        recordBtn.className = 'teleop__button teleop__button--primary';
        
        if (recordingStatus) {
            recordingStatus.textContent = 'Stopped';
            recordingStatus.className = 'teleop__status teleop__status--inactive';
        }
        
        exportBtn.disabled = false;
    }
});

exportBtn.addEventListener('click', exportData);

// Update instruction in real-time
instructionInput.addEventListener('input', (e) => {
    currentInstruction = e.target.value || 'idle';
});

// ============================================
// MEDIAPIPE INITIALIZATION
// ============================================
const hands = new Hands({
    locateFile: (file) => {
        return `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`;
    }
});

hands.setOptions({
    maxNumHands: 1,  // Only need one hand for teleop
    modelComplexity: 1,
    minDetectionConfidence: 0.5,
    minTrackingConfidence: 0.5
});

hands.onResults(onResults);

// ============================================
// CAMERA SETUP
// ============================================
const camera = new Camera(videoElement, {
    onFrame: async () => {
        await hands.send({ image: videoElement });
    },
    width: 1280,
    height: 720
});

camera.start();
