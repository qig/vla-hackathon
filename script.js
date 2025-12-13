class RobotArm {
    constructor(x, y, linkLengths) {
        this.baseX = x;
        this.baseY = y;
        this.links = linkLengths; // Array of lengths
        this.angles = new Array(linkLengths.length).fill(0);

        // Explicit Joint Limits
        // Link 1 (Base): +/- 90 degrees relative to Up (-90). Total range -180 to 0.
        // Link 2 (Elbow): 0 to +150 degrees
        this.limits = [];
        const toRad = Math.PI / 180;

        if (this.links.length === 3) {
            this.angles = [-Math.PI / 2, 0.1, 0.1];
            this.limits = [
                { min: -Math.PI, max: 0 },                  // Base
                { min: 0, max: 150 * toRad },               // Joint 1
                { min: 0, max: 150 * toRad }                // Joint 2
            ];
        } else {
            this.angles = [-Math.PI / 2, 0.1];
            this.limits = [
                { min: -Math.PI, max: 0 },                  // Base
                { min: 0, max: 150 * toRad }                // Joint 1
            ];
        }
    }

    solveIK(targetX, targetY) {
        const maxIterations = 10;
        const maxAngularSpeed = 5 * (Math.PI / 180); // ~5 degrees per frame (300 deg/s)

        let totalLength = this.links.reduce((a, b) => a + b, 0);
        let distToBase = Math.hypot(targetX - this.baseX, targetY - this.baseY);

        if (distToBase > totalLength) {
            let ratio = totalLength / distToBase;
            targetX = this.baseX + (targetX - this.baseX) * ratio;
            targetY = this.baseY + (targetY - this.baseY) * ratio;
        }

        let tempAngles = [...this.angles];

        for (let iter = 0; iter < maxIterations; iter++) {
            for (let i = this.links.length - 1; i >= 0; i--) {
                let pivotX = this.baseX;
                let pivotY = this.baseY;
                let angleSum = 0;
                for (let j = 0; j < i; j++) {
                    angleSum += tempAngles[j];
                    pivotX += this.links[j] * Math.cos(angleSum);
                    pivotY += this.links[j] * Math.sin(angleSum);
                }

                let endX = this.baseX;
                let endY = this.baseY;
                let absAngle = 0;
                for (let j = 0; j < this.links.length; j++) {
                    absAngle += tempAngles[j];
                    endX += this.links[j] * Math.cos(absAngle);
                    endY += this.links[j] * Math.sin(absAngle);
                }

                let vEndX = endX - pivotX;
                let vEndY = endY - pivotY;
                let vTargetX = targetX - pivotX;
                let vTargetY = targetY - pivotY;

                let angEnd = Math.atan2(vEndY, vEndX);
                let angTarget = Math.atan2(vTargetY, vTargetX);
                let diff = angTarget - angEnd;

                // Normalize diff
                while (diff > Math.PI) diff -= Math.PI * 2;
                while (diff < -Math.PI) diff += Math.PI * 2;

                // Clamp velocity (prevent flipping)
                if (diff > maxAngularSpeed) diff = maxAngularSpeed;
                if (diff < -maxAngularSpeed) diff = -maxAngularSpeed;

                tempAngles[i] += diff;

                // Keep angles normalized for limit checking
                while (tempAngles[i] > Math.PI) tempAngles[i] -= Math.PI * 2;
                while (tempAngles[i] < -Math.PI) tempAngles[i] += Math.PI * 2;

                // Enforce Joint Limits
                const limit = this.limits[i];
                if (tempAngles[i] < limit.min) tempAngles[i] = limit.min;
                if (tempAngles[i] > limit.max) tempAngles[i] = limit.max;
            }
        }

        return tempAngles;
    }

    update(targetX, targetY) {
        const groundY = canvas.height - 50;
        if (targetY > groundY - 10) targetY = groundY - 10;

        const newAngles = this.solveIK(targetX, targetY);

        let actions = [];
        for (let i = 0; i < this.angles.length; i++) {
            actions.push(newAngles[i] - this.angles[i]);
            this.angles[i] = newAngles[i];
        }

        return actions;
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

// --- Helpers ---
function drawTimer(ctx, timeLeft) {
    // Upper right corner
    const x = canvas.width - 20;
    const y = 50;

    ctx.textAlign = 'right';
    ctx.font = 'bold 30px monospace';

    // Color logic: Yellow normally, Red if < 5s
    ctx.fillStyle = timeLeft <= 5.0 ? '#ff3333' : '#ffff00';

    ctx.fillText(`Time: ${timeLeft.toFixed(1)}s`, x, y);
    ctx.textAlign = 'left'; // Reset
}

// --- Task System ---

class Task {
    constructor(robot) {
        this.robot = robot;
    }
    update(mouseX, mouseY, dt) { }
    draw(ctx) { }
    getInstruction() { return ""; }
    getState() { return []; }
    getAction() { return []; }
    getGoal() { return { x: 0, y: 0 }; }
}

class ReachTask extends Task {
    constructor(robot) {
        super(robot);
        this.targetX = 0;
        this.targetY = 0;
        this.goalX = 0;
        this.goalY = 0;
        this.reset();
        this.lastAction = [];
    }

    reset() {
        const groundY = canvas.height - 50;
        const minX = 100;
        const maxX = canvas.width - 100;
        const minY = 50;
        const maxY = groundY - 100;

        let attempts = 0;
        const totalLength = this.robot.links.reduce((a, b) => a + b, 0);

        do {
            this.goalX = minX + Math.random() * (maxX - minX);
            this.goalY = minY + Math.random() * (maxY - minY);
            const dist = Math.hypot(this.goalX - this.robot.baseX, this.goalY - this.robot.baseY);
            if (dist < totalLength * 0.95) break;
            attempts++;
        } while (attempts < 20);

        this.doneTimer = null;
        this.success = false;
        this.justSucceeded = false;

        // Add Timer
        this.timeLeft = 15.0;
        this.failed = false;
        this.justFailed = false;
    }

    update(mouseX, mouseY, dt) {
        this.justSucceeded = false;
        this.justFailed = false;

        // Timer Logic
        if (!this.success && !this.failed) {
            this.timeLeft -= dt;
            if (this.timeLeft <= 0) {
                this.timeLeft = 0;
                this.failed = true;
                this.justFailed = true;
                if (!this.doneTimer) {
                    this.doneTimer = setTimeout(() => {
                        recorder.downloadCSV();
                        recorder.reset();
                        this.reset();
                    }, 2000);
                }
            }
        }

        if (this.failed) return; // Wait for reset

        this.targetX = mouseX;
        this.targetY = mouseY;
        this.lastAction = this.robot.update(this.targetX, this.targetY);

        const tip = this.robot.getTipPosition();
        const dist = Math.hypot(tip.x - this.goalX, tip.y - this.goalY);

        if (!this.success && dist < 15) {
            this.success = true;
            this.justSucceeded = true;
            if (!this.doneTimer) {
                this.doneTimer = setTimeout(() => {
                    recorder.downloadCSV();
                    recorder.reset();
                    this.reset();
                }, 1000);
            }
        }
    }

    draw(ctx) {
        ctx.fillStyle = this.success ? '#00ff00' : 'red';
        ctx.beginPath();
        ctx.arc(this.goalX, this.goalY, 10, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = 'rgba(255, 255, 255, 0.3)';
        ctx.beginPath();
        ctx.arc(this.targetX, this.targetY, 5, 0, Math.PI * 2);
        ctx.fill();

        drawTimer(ctx, this.timeLeft);
    }

    getInstruction() {
        if (this.failed) return "TIMEOUT! Resetting...";
        if (this.success) return "Great! Moving goal...";
        return "Move arm tip to the Red Dot";
    }

    getState() {
        return [
            ...this.robot.angles,
            this.goalX,
            this.goalY
        ];
    }

    getGoal() { return { x: this.goalX, y: this.goalY }; }

    getAction() { return this.lastAction; }
}

class PickAndPlaceTask extends Task {
    constructor(robot) {
        super(robot);
        this.bucketWidth = 60;
        this.bucketHeight = 50;
        this.reset();
        this.lastAction = [];
    }

    reset() {
        const groundY = canvas.height - 50;
        const minX = this.robot.baseX + 50;
        const maxX = canvas.width - 50;
        const totalLength = this.robot.links.reduce((a, b) => a + b, 0);
        const reachLimit = totalLength * 0.95;

        let valid = false;
        let attempts = 0;

        while (!valid && attempts < 50) {
            attempts++;
            this.ballX = minX + Math.random() * (maxX - minX);
            this.ballY = groundY - 10;
            this.bucketX = minX + Math.random() * (maxX - minX - this.bucketWidth);
            this.bucketY = groundY - this.bucketHeight;

            const distBall = Math.hypot(this.ballX - this.robot.baseX, this.ballY - this.robot.baseY);
            const bucketCenterX = this.bucketX + this.bucketWidth / 2;
            const distBucket = Math.hypot(bucketCenterX - this.robot.baseX, this.bucketY - this.robot.baseY);
            const separation = Math.abs(this.ballX - bucketCenterX);

            if (distBall < reachLimit && distBucket < reachLimit && separation > 50) {
                valid = true;
            }
        }

        this.state = 'REACHING_BALL';
        this.holding = false;
        this.currentTx = this.ballX;
        this.currentTy = this.ballY;
        this.doneTimer = null;

        this.timeLeft = 15.0;
        this.failed = false;
        this.justFailed = false;
        this.justSucceeded = false;
    }

    update(mouseX, mouseY, dt) {
        this.justFailed = false;
        this.justSucceeded = false;

        if (this.failed) {
            if (!this.doneTimer) {
                this.doneTimer = setTimeout(() => {
                    recorder.downloadCSV();
                    recorder.reset();
                    this.reset();
                }, 2000);
            }
            return;
        }

        if (this.state !== 'DONE') {
            this.timeLeft -= dt;
            if (this.timeLeft <= 0) {
                this.timeLeft = 0;
                this.failed = true;
                this.justFailed = true;
                this.state = 'FAILED';
                this.holding = false;
            }
        }

        this.currentTx = mouseX;
        this.currentTy = mouseY;

        this.lastAction = this.robot.update(this.currentTx, this.currentTy);

        const tip = this.robot.getTipPosition();
        const distToBall = Math.hypot(tip.x - this.ballX, tip.y - this.ballY);

        if (!this.holding && distToBall < 20) {
            this.holding = true;
            this.state = 'REACHING_BUCKET';
        }

        if (this.holding) {
            this.ballX = tip.x;
            this.ballY = tip.y;

            if (tip.x > this.bucketX && tip.x < this.bucketX + this.bucketWidth &&
                tip.y > this.bucketY && tip.y < this.bucketY + this.bucketHeight) {
                this.holding = false;
                this.state = 'DONE';
                this.justSucceeded = true;
                this.ballX = this.bucketX + this.bucketWidth / 2;
                this.ballY = this.bucketY + this.bucketHeight - 10;

                if (!this.doneTimer) {
                    this.doneTimer = setTimeout(() => {
                        recorder.downloadCSV();
                        recorder.reset();
                        this.reset();
                    }, 1500);
                }
            }
        }
    }

    draw(ctx) {
        ctx.fillStyle = '#555';
        ctx.fillRect(this.bucketX, this.bucketY, this.bucketWidth, this.bucketHeight);
        ctx.fillStyle = '#888';
        ctx.fillRect(this.bucketX + 5, this.bucketY + 5, this.bucketWidth - 10, this.bucketHeight - 5);

        ctx.fillStyle = 'red';
        ctx.beginPath();
        ctx.arc(this.ballX, this.ballY, 10, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = 'rgba(255, 255, 255, 0.3)';
        ctx.beginPath();
        ctx.arc(this.currentTx, this.currentTy, 5, 0, Math.PI * 2);
        ctx.fill();

        drawTimer(ctx, this.timeLeft);
    }

    getInstruction() {
        if (this.state === 'FAILED') return "TIMEOUT! Resetting...";
        if (this.state === 'REACHING_BALL') return "Pick up the red ball";
        if (this.state === 'REACHING_BUCKET') return "Place ball in the bucket";
        if (this.state === 'DONE') return "Success! Refreshing...";
        return "Pick and Place";
    }

    getState() {
        let tx = this.ballX;
        let ty = this.ballY;
        if (this.holding) {
            tx = this.bucketX + this.bucketWidth / 2;
            ty = this.bucketY;
        }
        return [...this.robot.angles, tx, ty];
    }

    getGoal() {
        let tx = this.ballX;
        let ty = this.ballY;
        if (this.holding) {
            tx = this.bucketX + this.bucketWidth / 2;
            ty = this.bucketY;
        }
        return { x: tx, y: ty };
    }

    getAction() { return this.lastAction; }
}

// --- Data Recorder ---

class DataRecorder {
    constructor() {
        this.data = [];
        this.startTime = Date.now();
    }

    record(task, robot, commandX, commandY) {
        const now = Date.now();
        const goal = task.getGoal();
        const action = task.getAction();

        const row = {
            timestamp: now - this.startTime,
            taskType: task instanceof ReachTask ? "Reach" : "PickPlace",
            instruction: task.getInstruction(),
            q1: robot.angles[0] || 0,
            q2: robot.angles[1] || 0,
            q3: robot.angles[2] || 0,
            commandX: commandX.toFixed(2),
            commandY: commandY.toFixed(2),
            goalX: goal.x.toFixed(2),
            goalY: goal.y.toFixed(2),
            dq1: (action[0] || 0).toFixed(4),
            dq2: (action[1] || 0).toFixed(4),
            dq3: (action[2] || 0).toFixed(4),
            success: task.success || task.justSucceeded ? 1 : 0,
            failed: task.failed || task.justFailed ? 1 : 0
        };

        this.data.push(row);
    }

    saveData() {
        if (this.data.length === 0) {
            console.warn("No data to save!");
            return;
        }

        const headers = [
            "timestamp", "taskType", "instruction",
            "q1", "q2", "q3",
            "commandX", "commandY", "goalX", "goalY",
            "dq1", "dq2", "dq3",
            "success", "failed"
        ];

        let csvContent = headers.join(",") + "\n";

        this.data.forEach(row => {
            const values = headers.map(header => {
                let val = row[header];
                if (typeof val === 'string' && val.includes(',')) {
                    val = `"${val}"`;
                }
                return val;
            });
            csvContent += values.join(",") + "\n";
        });

        const filename = `robotic_arm_data_${Date.now()}.csv`;

        // Attempt to save to local server
        fetch('http://localhost:8000/save', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                filename: filename,
                content: csvContent
            })
        })
            .then(response => {
                if (response.ok) {
                    console.log("Data saved to server successfully.");
                } else {
                    console.warn("Server save failed, falling back to download.");
                    this.triggerDownload(csvContent, filename);
                }
            })
            .catch(error => {
                console.warn("Server unreachable, falling back to download.", error);
                this.triggerDownload(csvContent, filename);
            });
    }

    triggerDownload(csvContent, filename) {
        const encodedUri = encodeURI("data:text/csv;charset=utf-8," + csvContent);
        const link = document.createElement("a");
        link.setAttribute("href", encodedUri);
        link.setAttribute("download", filename);
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
    }

    downloadCSV() {
        this.saveData();
    }

    reset() {
        this.data = [];
        this.startTime = Date.now();
    }
}


// --- Main ---

const canvas = document.getElementById('sim-canvas');
const ctx = canvas.getContext('2d');
const uiInstruction = document.getElementById('instruction-val');
const uiState = document.getElementById('state-val');
const uiAction = document.getElementById('action-val');
// const armTypeRadios = document.getElementsByName('armType'); // Removed
const btnDownload = document.getElementById('btn-download');

function resize() {
    canvas.width = window.innerWidth;
    canvas.height = window.innerHeight;
}
window.addEventListener('resize', resize);
resize();

function createRobot() {
    const groundY = canvas.height - 50;
    // Fixed to 3-Link Arm
    return new RobotArm(canvas.width / 2, groundY, [100, 100, 100]);
}

let robot = createRobot();

let currentTaskIdx = 0;
const tasks = [
    new ReachTask(robot),
    new PickAndPlaceTask(robot)
];
let currentTask = tasks[0];
const recorder = new DataRecorder();

let mouseX = canvas.width / 2 + 100;
let mouseY = canvas.height / 2;

window.addEventListener('mousemove', (e) => {
    mouseX = e.clientX;
    mouseY = e.clientY;
});

// function switchArm(type) { ... } // Removed

window.addEventListener('keydown', (e) => {
    if (e.key === '1') {
        currentTaskIdx = 0;
        updateTask();
    } else if (e.key === '2') {
        currentTaskIdx = 1;
        updateTask();
        tasks[1].reset();
    } else if (e.key.toLowerCase() === 'r') {
        if (currentTask.reset) currentTask.reset();
    }
});

btnDownload.addEventListener('click', () => {
    recorder.downloadCSV();
});

function updateTask() {
    currentTask = tasks[currentTaskIdx];
    currentTask.robot = robot;
}

// armTypeRadios.forEach(...) // Removed

let lastTime = performance.now();

function loop(currentTime) {
    const dt = (currentTime - lastTime) / 1000;
    lastTime = currentTime;

    ctx.fillStyle = '#222';
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    const groundY = canvas.height - 50;
    ctx.fillStyle = '#444';
    ctx.fillRect(0, groundY, canvas.width, 50);

    currentTask.update(mouseX, mouseY, dt);

    recorder.record(currentTask, robot, mouseX, mouseY);

    currentTask.draw(ctx);
    robot.draw(ctx);

    uiInstruction.textContent = currentTask.getInstruction();

    const fmt = (n) => n.toFixed(3);
    const state = currentTask.getState();
    const stateStr = state.map(fmt).join(', ');
    uiState.textContent = `[${stateStr}]`;

    const action = currentTask.getAction();
    const actionStr = action.map(fmt).join(', ');
    uiAction.textContent = `[${actionStr}]`;

    requestAnimationFrame(loop);
}

loop(performance.now());
