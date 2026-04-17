import * as tf from '@tensorflow/tfjs';
import * as cocoSsd from '@tensorflow-models/coco-ssd';

// UI Elements
const video = document.getElementById('webcam');
const canvas = document.getElementById('overlay-canvas');
const ctx = canvas.getContext('2d');
const loadingOverlay = document.getElementById('loading-overlay');
const fpsCounter = document.getElementById('fps-counter');
const detectedList = document.getElementById('detected-list');
const historyLogList = document.getElementById('history-log-list');

// Status Elements
const webcamStatus = document.getElementById('webcam-status');
const webcamText = document.getElementById('webcam-text');
const modelStatus = document.getElementById('model-status');
const modelText = document.getElementById('model-text');

// Controls
const toggleBoxes = document.getElementById('toggle-boxes');
const togglePause = document.getElementById('toggle-pause');

// State
let model = null;
let isDetecting = true;
let showBoxes = true;
let lastFrameTime = performance.now();
let frameCount = 0;
let fps = 0;
let animationId = null;

// Object tracking for debounce (smooth UI)
// Key: object class name, Value: { framesPresent: 0, isActive: false }
const targetObjects = {
  'person': { id: 'card-person', frames: 0, active: false, threshold: 10, timeoutFrames: 20 },
  'cell phone': { id: 'card-cell-phone', frames: 0, active: false, threshold: 8, timeoutFrames: 15 },
  'bottle': { id: 'card-bottle', frames: 0, active: false, threshold: 8, timeoutFrames: 15 },
  'laptop': { id: 'card-laptop', frames: 0, active: false, threshold: 10, timeoutFrames: 20 },
  'book': { id: 'card-book', frames: 0, active: false, threshold: 8, timeoutFrames: 15 },
  'cup': { id: 'card-cup', frames: 0, active: false, threshold: 8, timeoutFrames: 15 }
};

// Configuration
const CONFIDENCE_THRESHOLD = 0.6;
const BOX_COLOR = '#00f0ff';
const FONT = '16px Outfit, sans-serif';

async function init() {
  setupParticles();
  
  // Setup Webcam
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false
    });
    video.srcObject = stream;
    
    video.onloadedmetadata = async () => {
      await video.play();
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      webcamStatus.className = 'status-indicator green';
      webcamText.textContent = 'Camera Active';
      
      // Load Model only after camera is ready
      loadModel();
    };

  } catch (err) {
    console.error("Error accessing webcam:", err);
    webcamStatus.className = 'status-indicator red';
    webcamText.textContent = 'Camera Error';
    loadingOverlay.innerHTML = '<p class="error">Failed to access camera. Please allow permissions.</p>';
  }
}

async function loadModel() {
  try {
    await tf.ready();
    
    model = await cocoSsd.load({ base: 'lite_mobilenet_v2' });
    
    modelStatus.className = 'status-indicator green';
    modelText.textContent = 'AI Active';
    loadingOverlay.style.opacity = '0';
    setTimeout(() => { loadingOverlay.style.display = 'none'; }, 500);

    // Start detection loop
    detectFrame();
  } catch (err) {
    console.error("Error loading model:", err);
    modelStatus.className = 'status-indicator red';
    modelText.textContent = 'Model Error';
  }
}

async function detectFrame() {
  if (!isDetecting) return;

  // Calculate FPS
  const now = performance.now();
  frameCount++;
  if (now - lastFrameTime >= 1000) {
    fps = frameCount;
    frameCount = 0;
    lastFrameTime = now;
    fpsCounter.textContent = `${fps} FPS`;
  }

  // Detect using model
  if (video.readyState === 4) {
    const predictions = await model.detect(video);
    
    // Clear canvas
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    
    // Sort logic
    const highConfPredictions = predictions
      .filter(p => p.score >= CONFIDENCE_THRESHOLD)
      .sort((a, b) => b.score - a.score);

    // Draw boxes
    if (showBoxes) {
      highConfPredictions.forEach(pred => {
        const [x, y, width, height] = pred.bbox;
        const text = `${pred.class} (${Math.round(pred.score * 100)}%)`;

        // Canvas is mirrored because video is mirrored via CSS
        // but wait, video scaleX(-1) in CSS only flips visual, internal coord system is same.
        // We need to mirror coordinates horizontally to match the mirrored CSS!
        const mirroredX = canvas.width - x - width;

        // Draw bounding box
        ctx.strokeStyle = BOX_COLOR;
        ctx.lineWidth = 3;
        ctx.strokeRect(mirroredX, y, width, height);

        // Draw label background
        ctx.fillStyle = BOX_COLOR;
        ctx.font = FONT;
        const textWidth = ctx.measureText(text).width;
        ctx.fillRect(mirroredX, y > 25 ? y - 25 : y, textWidth + 10, 25);

        // Draw label text
        ctx.fillStyle = '#000000';
        ctx.fillText(text, mirroredX + 5, y > 25 ? y - 7 : y + 18);
      });
    }

    updateUI(highConfPredictions);
  }

  animationId = requestAnimationFrame(detectFrame);
}

function updateUI(predictions) {
  // Update Top 3 list efficiently to prevent blinking animations. Sort alphabetically to stop rows jumping around.
  const top3 = predictions.slice(0, 3).sort((a, b) => a.class.localeCompare(b.class));
  
  if (top3.length === 0) {
    if (detectedList.children.length === 0 || !detectedList.children[0].classList.contains('empty-list')) {
      detectedList.innerHTML = '<li class="empty-list">No high-confidence objects</li>';
    }
  } else {
    // Remove empty-list message if present
    if (detectedList.children[0] && detectedList.children[0].classList.contains('empty-list')) {
      detectedList.innerHTML = '';
    }

    // Adjust list items to match the number of predictions
    while (detectedList.children.length > top3.length) {
      detectedList.removeChild(detectedList.lastChild);
    }
    while (detectedList.children.length < top3.length) {
      const li = document.createElement('li');
      li.innerHTML = `<span></span> <span class="conf-pill"></span>`;
      detectedList.appendChild(li);
    }

    // Update text content of existing elements
    top3.forEach((p, index) => {
      const li = detectedList.children[index];
      const nameSpan = li.children[0];
      const confSpan = li.children[1];
      
      const newScore = `${Math.round(p.score * 100)}%`;
      
      if (nameSpan.textContent !== p.class) nameSpan.textContent = p.class;
      if (confSpan.textContent !== newScore) confSpan.textContent = newScore;
    });
  }

  // Update Debouncers for target objects
  const currentObjects = new Set(predictions.map(p => p.class));

  for (const obj in targetObjects) {
    const state = targetObjects[obj];
    const card = document.getElementById(state.id);

    if (currentObjects.has(obj)) {
      // Object currently seen
      state.frames++;
      state.absenceFrames = 0;
      if (state.frames >= state.threshold && !state.active) {
        state.active = true;
        card.classList.remove('hidden');
        logHistoryEvent(obj);
      }
    } else {
      // Object not seen
      if (state.active) {
        state.absenceFrames = (state.absenceFrames || 0) + 1;
        if (state.absenceFrames > state.timeoutFrames) {
          state.active = false;
          state.frames = 0;
          card.classList.add('hidden');
        }
      } else {
        state.frames = Math.max(0, state.frames - 1);
      }
    }
  }
}

function logHistoryEvent(objectName) {
  if (historyLogList && historyLogList.children[0] && historyLogList.children[0].classList.contains('empty-list')) {
    historyLogList.innerHTML = '';
  }
  const li = document.createElement('li');
  const time = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
  li.innerHTML = `<span style="color: var(--neon-cyan)">[${time}]</span> Target acquired: <strong>${objectName.toUpperCase()}</strong>`;
  // Add animation to the history log items dynamically
  li.style.animation = 'slide-in 0.3s ease forwards';
  
  if (historyLogList) {
    historyLogList.prepend(li);
    if (historyLogList.children.length > 30) {
      historyLogList.removeChild(historyLogList.lastChild);
    }
  }
}

// Event Listeners
toggleBoxes.addEventListener('change', (e) => {
  showBoxes = e.target.checked;
  if (!showBoxes && ctx) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
  }
});

togglePause.addEventListener('click', () => {
  isDetecting = !isDetecting;
  if (isDetecting) {
    togglePause.textContent = 'Pause';
    togglePause.classList.remove('danger');
    togglePause.classList.add('primary-glow');
    detectFrame();
  } else {
    togglePause.textContent = 'Resume';
    togglePause.classList.add('danger');
    togglePause.classList.remove('primary-glow');
    cancelAnimationFrame(animationId);
  }
});

// Particles background
function setupParticles() {
  const c = document.getElementById('particles-canvas');
  const cx = c.getContext('2d');
  let particles = [];

  function resize() {
    c.width = window.innerWidth;
    c.height = window.innerHeight;
  }
  window.addEventListener('resize', resize);
  resize();

  for(let i=0; i<50; i++) {
    particles.push({
      x: Math.random() * c.width,
      y: Math.random() * c.height,
      radius: Math.random() * 2 + 1,
      vx: (Math.random() - 0.5) * 0.5,
      vy: (Math.random() - 0.5) * 0.5
    });
  }

  function drawParticles() {
    cx.clearRect(0, 0, c.width, c.height);
    cx.fillStyle = 'rgba(0, 240, 255, 0.4)';
    particles.forEach(p => {
      p.x += p.vx;
      p.y += p.vy;
      if (p.x < 0 || p.x > c.width) p.vx *= -1;
      if (p.y < 0 || p.y > c.height) p.vy *= -1;
      
      cx.beginPath();
      cx.arc(p.x, p.y, p.radius, 0, Math.PI * 2);
      cx.fill();
    });
    requestAnimationFrame(drawParticles);
  }
  drawParticles();
}

// Bootstrap
window.addEventListener('DOMContentLoaded', init);
