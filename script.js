class RobotArm {
    constructor(x, y, linkLengths) {
        this.baseX = x;
        this.baseY = y;
        this.links = linkLengths; // Array of lengths
        this.angles = new Array(linkLengths.length).fill(0);

        if (this.links.length === 3) {
            this.angles = [-Math.PI / 2, 0.1, 0.1];
        } else {
            this.angles = [-Math.PI / 2, 0.1];
        }
    }

    getLimits(index) {
        if (index === 0) return { min: -Math.PI, max: 0 };
        return { min: -2.6, max: 2.6 };
    }

    solveIK(targetX, targetY) {
        const errorThreshold = 0.1;
        const maxIterations = 10;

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

                tempAngles[i] += diff;

                while (tempAngles[i] > Math.PI) tempAngles[i] -= Math.PI * 2;
                while (tempAngles[i] < -Math.PI) tempAngles[i] += Math.PI * 2;

                const limits = this.getLimits(i);
                if (tempAngles[i] < limits.min) tempAngles[i] = limits.min;
                if (tempAngles[i] > limits.max) tempAngles[i] = limits.max;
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
}

class ReachTask extends Task {
    constructor(robot) {
        super(robot);
        this.targetX = 0; // Mouse Target
        this.targetY = 0;
        this.goalX = 0;   // Fixed Goal
        this.goalY = 0;
        this.reset();
        this.lastAction = [];
    }

    reset() {
        // Randomize goal
        const groundY = canvas.height - 50;
        const minX = 100;
        const maxX = canvas.width - 100;
        const minY = 50;
        const maxY = groundY - 100;

        let attempts = 0;
        // Total arm length constraint
        const totalLength = this.robot.links.reduce((a, b) => a + b, 0);

        do {
            this.goalX = minX + Math.random() * (maxX - minX);
            this.goalY = minY + Math.random() * (maxY - minY);

            // Separation from base to goal
            const dist = Math.hypot(this.goalX - this.robot.baseX, this.goalY - this.robot.baseY);

            // Condition: Distance < Total Length * 0.95 (to be safely reachable)
            // User said "most of time". We'll enforce it strict or soft.
            // Let's enforce strict for better UX.
            if (dist < totalLength * 0.95) break;

            attempts++;
        } while (attempts < 20);

        this.doneTimer = null;
        this.success = false;
    }

    update(mouseX, mouseY, dt) {
        // Mouse controls Arm Target
        this.targetX = mouseX;
        this.targetY = mouseY;
        this.lastAction = this.robot.update(this.targetX, this.targetY);

        // Check if Tip touches Goal
        const tip = this.robot.getTipPosition();
        const dist = Math.hypot(tip.x - this.goalX, tip.y - this.goalY);

        if (!this.success && dist < 15) {
            this.success = true;
            if (!this.doneTimer) {
                this.doneTimer = setTimeout(() => {
                    this.reset();
                }, 1000);
            }
        }
    }

    draw(ctx) {
        // Draw Goal (Fixed Red Dot)
        ctx.fillStyle = this.success ? '#00ff00' : 'red';
        ctx.beginPath();
        ctx.arc(this.goalX, this.goalY, 10, 0, Math.PI * 2);
        ctx.fill();

        // Draw Mouse Target (Ghost/Guides)
        ctx.fillStyle = 'rgba(255, 255, 255, 0.3)';
        ctx.beginPath();
        ctx.arc(this.targetX, this.targetY, 5, 0, Math.PI * 2);
        ctx.fill();
    }

    getInstruction() {
        if (this.success) return "Great! Moving goal...";
        return "Use mouse to move arm tip to the Red Dot";
    }

    getState() {
        return [
            ...this.robot.angles,
            this.goalX, // State should probably reflect 'Game Goal'
            this.goalY
        ];
    }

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
        const minX = this.robot.baseX + 100;
        const maxX = canvas.width - 50;

        this.ballX = minX + Math.random() * (maxX - minX);
        this.ballY = groundY - 10;

        this.bucketX = minX + Math.random() * (maxX - minX - this.bucketWidth);
        this.bucketY = groundY - this.bucketHeight;

        if (Math.abs(this.ballX - (this.bucketX + this.bucketWidth / 2)) < 50) {
            this.reset();
            return;
        }

        this.state = 'REACHING_BALL';
        this.holding = false;
        this.currentTx = this.ballX;
        this.currentTy = this.ballY;
        this.doneTimer = null;

        this.timeLeft = 15.0; // Seconds
        this.failed = false;
    }

    update(mouseX, mouseY, dt) {
        if (this.failed) {
            if (!this.doneTimer) {
                this.doneTimer = setTimeout(() => {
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
                this.state = 'FAILED';
                this.holding = false;
            }
        }

        // Mouse controls Arm Target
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
                this.ballX = this.bucketX + this.bucketWidth / 2;
                this.ballY = this.bucketY + this.bucketHeight - 10;

                if (!this.doneTimer) {
                    this.doneTimer = setTimeout(() => {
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

        // Draw Timer
        ctx.fillStyle = this.timeLeft <= 5.0 ? '#ff3333' : '#ffff00'; // Red if low, else Yellow
        ctx.font = 'bold 30px monospace'; // Bigger
        ctx.textAlign = 'right';
        ctx.fillText(`Time: ${this.timeLeft.toFixed(1)}s`, canvas.width - 20, 50);
        ctx.textAlign = 'left';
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

        return [
            ...this.robot.angles,
            tx,
            ty
        ];
    }

    getAction() { return this.lastAction; }
}


// --- Main ---

const canvas = document.getElementById('sim-canvas');
const ctx = canvas.getContext('2d');
const uiInstruction = document.getElementById('instruction-val');
const uiState = document.getElementById('state-val');
const uiAction = document.getElementById('action-val');
const armTypeRadios = document.getElementsByName('armType');

function resize() {
    canvas.width = window.innerWidth;
    canvas.height = window.innerHeight;
}
window.addEventListener('resize', resize);
resize();

function createRobot(type) {
    const groundY = canvas.height - 50;
    if (type === 3) {
        return new RobotArm(canvas.width / 2, groundY, [100, 100, 100]);
    } else {
        return new RobotArm(canvas.width / 2, groundY, [150, 150]);
    }
}

let currentArmType = 2;
let robot = createRobot(currentArmType);

let currentTaskIdx = 0;
const tasks = [
    new ReachTask(robot),
    new PickAndPlaceTask(robot)
];
let currentTask = tasks[0];

let mouseX = canvas.width / 2 + 100;
let mouseY = canvas.height / 2;

window.addEventListener('mousemove', (e) => {
    mouseX = e.clientX;
    mouseY = e.clientY;
});

function switchArm(type) {
    currentArmType = type;
    robot = createRobot(currentArmType);
    updateTask();

    // Sync UI
    for (let r of armTypeRadios) {
        if (parseInt(r.value) === type) r.checked = true;
    }
}

window.addEventListener('keydown', (e) => {
    if (e.key === '1') {
        currentTaskIdx = 0;
        updateTask();
    } else if (e.key === '2') {
        currentTaskIdx = 1;
        updateTask();
        tasks[1].reset();
    } else if (e.key === '3') {
        // Toggle
        let newType = (currentArmType === 2) ? 3 : 2;
        switchArm(newType);
    } else if (e.key.toLowerCase() === 'r') {
        if (currentTask.reset) currentTask.reset();
    }
});

function updateTask() {
    currentTask = tasks[currentTaskIdx];
    currentTask.robot = robot;
}

armTypeRadios.forEach(radio => {
    radio.addEventListener('change', (e) => {
        const type = parseInt(e.target.value);
        if (type !== currentArmType) switchArm(type);
    });
});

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
