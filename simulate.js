// VLA Policy Simulation - Uses same rendering as script.js
// but gets actions from trained VLA model via server

// --- Robot Arm (same as script.js) ---
class RobotArm {
    constructor(x, y, linkLengths) {
        this.baseX = x;
        this.baseY = y;
        this.links = linkLengths;
        this.angles = new Array(linkLengths.length).fill(0);

        const toRad = Math.PI / 180;

        if (this.links.length === 3) {
            this.angles = [-Math.PI / 2, 0.1, 0.1];
            this.limits = [
                { min: -Math.PI, max: 0 },
                { min: 0, max: 150 * toRad },
                { min: 0, max: 150 * toRad }
            ];
        } else {
            this.angles = [-Math.PI / 2, 0.1];
            this.limits = [
                { min: -Math.PI, max: 0 },
                { min: 0, max: 150 * toRad }
            ];
        }
    }

    getJointPositions(angles = this.angles) {
        const positions = [{ x: this.baseX, y: this.baseY }];
        let x = this.baseX;
        let y = this.baseY;
        let angleSum = 0;
        for (let i = 0; i < this.links.length; i++) {
            angleSum += angles[i];
            x += this.links[i] * Math.cos(angleSum);
            y += this.links[i] * Math.sin(angleSum);
            positions.push({ x, y });
        }
        return positions;
    }

    wouldPenetrateGround(angles) {
        const groundY = canvas.height - 50;
        const clearance = 6; // match joint radius
        const positions = this.getJointPositions(angles);
        // Allow the base joint to sit on the ground; prevent all other joints/links from going below it.
        for (let i = 1; i < positions.length; i++) {
            if (positions[i].y > groundY - clearance) return true;
        }
        return false;
    }

    clampAnglesToLimits(angles) {
        const clamped = [...angles];
        for (let i = 0; i < clamped.length; i++) {
            while (clamped[i] > Math.PI) clamped[i] -= Math.PI * 2;
            while (clamped[i] < -Math.PI) clamped[i] += Math.PI * 2;
            const limit = this.limits[i];
            if (clamped[i] < limit.min) clamped[i] = limit.min;
            if (clamped[i] > limit.max) clamped[i] = limit.max;
        }
        return clamped;
    }

    applyAction(action) {
        // Apply action (angle deltas), but never allow the arm to penetrate the ground.
        const fullAction = this.angles.map((_, i) => action[i] ?? 0);
        let chosenAngles = null;

        for (let k = 0; k < 10; k++) {
            const scale = Math.pow(0.5, k);
            const candidate = this.clampAnglesToLimits(
                this.angles.map((a, i) => a + fullAction[i] * scale)
            );
            if (!this.wouldPenetrateGround(candidate)) {
                chosenAngles = candidate;
                break;
            }
        }

        if (chosenAngles !== null) {
            this.angles = chosenAngles;
        }
    }

    getTipPosition() {
        let x = this.baseX;
        let y = this.baseY;
        let angleSum = 0;
        for (let i = 0; i < this.links.length; i++) {
            angleSum += this.angles[i];
            x += this.links[i] * Math.cos(angleSum);
            y += this.links[i] * Math.sin(angleSum);
        }
        return { x, y };
    }

    getTotalReach() {
        return this.links.reduce((a, b) => a + b, 0);
    }

    reset() {
        this.angles = [-Math.PI / 2, 0.1, 0.1];
    }

    // Same draw function as script.js
    draw(ctx) {
        let x = this.baseX;
        let y = this.baseY;
        let angleSum = 0;

        ctx.lineWidth = 5;
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';

        for (let i = 0; i < this.links.length; i++) {
            let nextX = x + this.links[i] * Math.cos(angleSum + this.angles[i]);
            let nextY = y + this.links[i] * Math.sin(angleSum + this.angles[i]);

            ctx.strokeStyle = '#ffffff';
            ctx.beginPath();
            ctx.moveTo(x, y);
            ctx.lineTo(nextX, nextY);
            ctx.stroke();

            ctx.fillStyle = '#ff5722';
            ctx.beginPath();
            ctx.arc(x, y, 6, 0, Math.PI * 2);
            ctx.fill();

            x = nextX;
            y = nextY;
            angleSum += this.angles[i];
        }

        ctx.fillStyle = '#00bcd4';
        ctx.beginPath();
        ctx.arc(x, y, 6, 0, Math.PI * 2);
        ctx.fill();
    }
}

// --- Simulation State ---
const canvas = document.getElementById('sim-canvas');
const ctx = canvas.getContext('2d');

const uiStatus = document.getElementById('status-val');
const uiState = document.getElementById('state-val');
const uiAction = document.getElementById('action-val');
const uiDistance = document.getElementById('distance-val');
const uiSteps = document.getElementById('steps-val');
const uiInstruction = document.getElementById('instruction-val');

const btnStart = document.getElementById('btn-start');
const btnReset = document.getElementById('btn-reset');
const btnRandomGoal = document.getElementById('btn-random-goal');
const btnRetrain = document.getElementById('btn-retrain');
const uiData = document.getElementById('data-val');
const uiTraining = document.getElementById('training-val');
const trainingRow = document.getElementById('training-row');

function resize() {
    canvas.width = window.innerWidth;
    canvas.height = window.innerHeight;
}
window.addEventListener('resize', resize);
resize();

function createRobot() {
    const groundY = canvas.height - 50;
    return new RobotArm(canvas.width / 2, groundY, [100, 100, 100]);
}

let robot = createRobot();
let goalX = 0;
let goalY = 0;
let isRunning = false;
let stepCount = 0;
let maxSteps = 300;
let successThreshold = 15;
let lastAction = [0, 0, 0];
let modelLoaded = false;
let trajectory = []; // For trail visualization

// --- Goal Generation ---
function generateRandomGoal() {
    // Match data-collection ReachTask sampling, but restrict goals to the right side.
    const groundY = canvas.height - 50;
    const minX = robot.baseX + 50;
    const maxX = canvas.width - 100;
    const minY = 50;
    const maxY = groundY - 100;

    const reachLimit = robot.getTotalReach() * 0.95;

    let attempts = 0;
    do {
        goalX = minX + Math.random() * (maxX - minX);
        goalY = minY + Math.random() * (maxY - minY);
        const dist = Math.hypot(goalX - robot.baseX, goalY - robot.baseY);
        if (dist < reachLimit) break;
        attempts++;
    } while (attempts < 50);

    // Clamp for safety (in case of small windows).
    goalX = Math.max(minX, Math.min(canvas.width - 50, goalX));
    goalY = Math.max(minY, Math.min(maxY, goalY));
}

// Track if we were training (to detect completion)
let wasTraining = false;

// --- API Communication ---
async function checkModelStatus() {
    try {
        const response = await fetch('http://localhost:8000/model_status', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({})
        });
        const data = await response.json();
        modelLoaded = data.loaded;
        const modelError = data?.model?.error;

        // Handle training status
        if (data.training) {
            wasTraining = true;
            trainingRow.style.display = 'block';
            btnRetrain.disabled = true;
            btnRetrain.classList.add('training');
            btnRetrain.textContent = 'Training...';

            const ts = data.training_status;
            if (ts.status === 'training') {
                uiTraining.textContent = `Training... Epoch ${ts.epoch}/${ts.total_epochs} (loss: ${ts.val_loss.toFixed(4)})`;
                uiTraining.style.color = '#9c27b0';
                uiInstruction.textContent = `Training in progress: ${ts.epoch}/${ts.total_epochs} epochs`;
            } else if (ts.status === 'starting') {
                uiTraining.textContent = 'Starting training...';
                uiTraining.style.color = '#ff9800';
                uiInstruction.textContent = 'Initializing training...';
            }
        } else {
            btnRetrain.disabled = false;
            btnRetrain.classList.remove('training');
            btnRetrain.textContent = 'Retrain Model';

            const ts = data.training_status;
            if (ts.status === 'complete') {
                trainingRow.style.display = 'block';
                uiTraining.textContent = `Training finished! New model loaded. (loss: ${ts.best_val_loss.toFixed(4)})`;
                uiTraining.style.color = '#00ff00';

                // Show completion message if we just finished training
                if (wasTraining) {
                    uiInstruction.textContent = `Training complete! Model reloaded with ${ts.num_samples} samples. Ready to test.`;
                    wasTraining = false;
                }
            } else if (ts.status === 'failed') {
                trainingRow.style.display = 'block';
                uiTraining.textContent = `Training failed: ${ts.error}`;
                uiTraining.style.color = '#ff3333';

                if (wasTraining) {
                    uiInstruction.textContent = `Training failed: ${ts.error}`;
                    wasTraining = false;
                }
            } else {
                trainingRow.style.display = 'none';
            }
        }

        if (modelLoaded) {
            uiStatus.textContent = 'Model loaded - Ready';
            uiStatus.style.color = '#00ff00';
        } else {
            uiStatus.textContent = 'Model not loaded';
            uiStatus.style.color = '#ff3333';
            if (modelError) {
                uiInstruction.textContent = modelError;
            } else {
                uiInstruction.textContent = 'Model not loaded - Train first!';
            }
        }
    } catch (e) {
        uiStatus.textContent = 'Server not running - Start server.py';
        uiStatus.style.color = '#ff3333';
        modelLoaded = false;
    }
}

async function checkDataInfo() {
    try {
        const response = await fetch('http://localhost:8000/data_info', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ task_prefix: 'Reach' })
        });
        const data = await response.json();
        uiData.textContent = `${data.num_files} Reach files`;
        if (data.num_files < 2) {
            uiData.style.color = '#ff9800';
        } else {
            uiData.style.color = '#4caf50';
        }
    } catch (e) {
        uiData.textContent = 'Error';
        uiData.style.color = '#ff3333';
    }
}

async function startRetraining() {
    if (isRunning) {
        uiInstruction.textContent = 'Stop simulation before retraining';
        return;
    }

    try {
        btnRetrain.disabled = true;
        btnRetrain.classList.add('training');
        btnRetrain.textContent = 'Starting...';
        trainingRow.style.display = 'block';
        uiTraining.textContent = 'Initiating...';
        uiTraining.style.color = '#ff9800';

        const response = await fetch('http://localhost:8000/retrain', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                epochs: 100,
                task_prefix: 'Reach'
            })
        });

        const data = await response.json();

        if (response.ok) {
            uiInstruction.textContent = `Training started (${data.epochs} epochs)...`;
        } else {
            uiInstruction.textContent = `Error: ${data.error}`;
            btnRetrain.disabled = false;
            btnRetrain.classList.remove('training');
            btnRetrain.textContent = 'Retrain Model';
        }
    } catch (e) {
        uiInstruction.textContent = 'Failed to start training';
        btnRetrain.disabled = false;
        btnRetrain.classList.remove('training');
        btnRetrain.textContent = 'Retrain Model';
    }
}

async function predictAction(state) {
    try {
        const response = await fetch('http://localhost:8000/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ state })
        });
        const data = await response.json();
        return data.action;
    } catch (e) {
        console.error('Prediction failed:', e);
        return null;
    }
}

// --- Simulation Control ---
function resetSimulation() {
    robot = createRobot();
    generateRandomGoal();
    isRunning = false;
    stepCount = 0;
    lastAction = [0, 0, 0];
    trajectory = [];
    uiInstruction.textContent = 'Click "Start Simulation" or press Space to begin';
    btnStart.textContent = 'Start Simulation';
}

async function stepSimulation() {
    if (!isRunning || !modelLoaded) return;

    // Get current state
    const state = [...robot.angles, goalX, goalY];

    // Predict action from VLA model
    const action = await predictAction(state);

    if (!action) {
        uiStatus.textContent = 'Prediction error';
        uiStatus.style.color = '#ff3333';
        isRunning = false;
        return;
    }

    lastAction = action;

    // Apply action
    robot.applyAction(action);
    stepCount++;

    // Record trajectory for trail
    const tip = robot.getTipPosition();
    trajectory.push({ x: tip.x, y: tip.y });

    // Check distance to goal
    const distance = Math.hypot(tip.x - goalX, tip.y - goalY);

    // Update UI
    const fmt = (n) => n.toFixed(3);
    uiState.textContent = `[${state.map(fmt).join(', ')}]`;
    uiAction.textContent = `[${action.map(fmt).join(', ')}]`;
    uiDistance.textContent = `${distance.toFixed(1)} px`;
    uiSteps.textContent = `${stepCount} / ${maxSteps}`;

    // Check termination
    if (distance < successThreshold) {
        isRunning = false;
        uiInstruction.textContent = `SUCCESS! Reached goal in ${stepCount} steps`;
        uiStatus.textContent = 'Success!';
        uiStatus.style.color = '#00ff00';
        btnStart.textContent = 'Start Simulation';
        return;
    }

    if (stepCount >= maxSteps) {
        isRunning = false;
        uiInstruction.textContent = `Failed - Max steps reached (dist: ${distance.toFixed(1)}px)`;
        uiStatus.textContent = 'Failed';
        uiStatus.style.color = '#ff3333';
        btnStart.textContent = 'Start Simulation';
        return;
    }
}

function toggleSimulation() {
    if (!modelLoaded) {
        uiInstruction.textContent = 'Model not loaded! Start server.py with trained model';
        return;
    }

    if (isRunning) {
        isRunning = false;
        btnStart.textContent = 'Resume';
        uiInstruction.textContent = 'Paused - Click to resume';
    } else {
        if (stepCount === 0) {
            trajectory = [];
        }
        isRunning = true;
        btnStart.textContent = 'Pause';
        uiInstruction.textContent = 'Running VLA policy...';
        uiStatus.textContent = 'Running';
        uiStatus.style.color = '#ffff00';
    }
}

// --- Drawing ---
function draw() {
    // Background (same as script.js)
    ctx.fillStyle = '#222';
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    // Ground (same as script.js)
    const groundY = canvas.height - 50;
    ctx.fillStyle = '#444';
    ctx.fillRect(0, groundY, canvas.width, 50);

    // Draw workspace boundary
    ctx.strokeStyle = 'rgba(0, 255, 255, 0.2)';
    ctx.lineWidth = 2;
    ctx.setLineDash([5, 5]);
    ctx.beginPath();
    ctx.arc(robot.baseX, robot.baseY, robot.getTotalReach(), -Math.PI, 0);
    ctx.stroke();
    ctx.setLineDash([]);

    // Draw trajectory trail
    if (trajectory.length > 1) {
        ctx.strokeStyle = 'rgba(0, 188, 212, 0.4)';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(trajectory[0].x, trajectory[0].y);
        for (let i = 1; i < trajectory.length; i++) {
            ctx.lineTo(trajectory[i].x, trajectory[i].y);
        }
        ctx.stroke();
    }

    // Draw goal (same style as script.js ReachTask)
    const tip = robot.getTipPosition();
    const distance = Math.hypot(tip.x - goalX, tip.y - goalY);
    ctx.fillStyle = distance < successThreshold ? '#00ff00' : 'red';
    ctx.beginPath();
    ctx.arc(goalX, goalY, 10, 0, Math.PI * 2);
    ctx.fill();

    // Draw robot (same as script.js)
    robot.draw(ctx);

    // Draw step counter (similar to timer in script.js)
    ctx.textAlign = 'right';
    ctx.font = 'bold 24px monospace';
    ctx.fillStyle = stepCount >= maxSteps * 0.9 ? '#ff3333' : '#ffff00';
    ctx.fillText(`Steps: ${stepCount}/${maxSteps}`, canvas.width - 20, 40);

    // Draw distance
    ctx.fillStyle = distance < successThreshold ? '#00ff00' : '#ffffff';
    ctx.fillText(`Dist: ${distance.toFixed(1)}px`, canvas.width - 20, 70);
    ctx.textAlign = 'left';
}

// --- Main Loop ---
let lastStepTime = 0;
const stepInterval = 1000 / 60; // ~60 steps per second (matching training data rate)

async function loop(currentTime) {
    // Step simulation at fixed rate
    if (isRunning && currentTime - lastStepTime >= stepInterval) {
        await stepSimulation();
        lastStepTime = currentTime;
    }

    draw();
    requestAnimationFrame(loop);
}

// --- Event Handlers ---
btnStart.addEventListener('click', toggleSimulation);
btnReset.addEventListener('click', resetSimulation);
btnRandomGoal.addEventListener('click', () => {
    generateRandomGoal();
    stepCount = 0;
    trajectory = [];
    robot.reset();
    uiInstruction.textContent = 'New goal set - Press Space or Start';
});
btnRetrain.addEventListener('click', startRetraining);

window.addEventListener('keydown', (e) => {
    if (e.code === 'Space') {
        e.preventDefault();
        toggleSimulation();
    } else if (e.key.toLowerCase() === 'r') {
        resetSimulation();
    } else if (e.key.toLowerCase() === 'g') {
        generateRandomGoal();
        stepCount = 0;
        trajectory = [];
        robot.reset();
    }
});

// Allow clicking on canvas to set goal
canvas.addEventListener('click', (e) => {
    if (!isRunning) {
        const rect = canvas.getBoundingClientRect();
        const clickX = e.clientX - rect.left;
        const clickY = e.clientY - rect.top;

        // Check if within reachable workspace
        const dist = Math.hypot(clickX - robot.baseX, clickY - robot.baseY);
        if (dist <= robot.getTotalReach() * 0.95) {
            goalX = clickX;
            goalY = clickY;
            stepCount = 0;
            trajectory = [];
            robot.reset();
            uiInstruction.textContent = 'Goal set - Press Space or Start';
        }
    }
});

// --- Initialization ---
checkModelStatus();
checkDataInfo();
generateRandomGoal();
loop(0);

// Periodically check model status (faster when training)
let statusCheckInterval = null;
function startStatusPolling() {
    if (statusCheckInterval) clearInterval(statusCheckInterval);
    statusCheckInterval = setInterval(async () => {
        await checkModelStatus();
        // Poll faster during training
        if (wasTraining) {
            if (statusCheckInterval._interval !== 500) {
                clearInterval(statusCheckInterval);
                statusCheckInterval = setInterval(checkModelStatus, 500);
                statusCheckInterval._interval = 500;
            }
        } else {
            if (statusCheckInterval._interval !== 3000) {
                clearInterval(statusCheckInterval);
                statusCheckInterval = setInterval(checkModelStatus, 3000);
                statusCheckInterval._interval = 3000;
            }
        }
    }, 1000);
    statusCheckInterval._interval = 1000;
}
startStatusPolling();

// Check data info periodically
setInterval(checkDataInfo, 10000);
