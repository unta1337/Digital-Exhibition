let video;
let effectBuffer;
let noiseBuffer;
let noiseContext;
let faceDetector;
let handWorker;
let handBusy = false;
let handTrackingStats = null;
let hands = [];
let nextHandId = 0;
let handStatus = 'Waiting for webcam...';
let lastHandDetectionTime = -1;
let lastDetectionTime = -1;
let faceTrackingStarted = false;
let faceRegions = [];
let faceStatus = 'Waiting for webcam permission...';
let regions = [];
let dragStart = null;
let nextRegionColor = 0;
let interaction = null;
let pendingClick = null;
const clickDelay = 400;
const faceSmoothingMs = 90; // Higher values are smoother but follow more slowly.
const faceMinConfidence = 0.8;
const faceConfirmFrames = 3;

function setup() {
  createCanvas(windowWidth, windowHeight);
  effectBuffer = document.createElement('canvas');
  noiseBuffer = document.createElement('canvas');
  noiseBuffer.width = noiseBuffer.height = 64;
  noiseContext = noiseBuffer.getContext('2d', { willReadFrequently: true });
  noiseContext.imageSmoothingEnabled = false;
  video = createCapture(VIDEO, startFaceTracking);
  video.hide();
  cursor('crosshair');
}

async function startFaceTracking() {
  // Camera metadata can change more than once; keep one model and one loop.
  if (faceTrackingStarted) return;
  faceTrackingStarted = true;
  faceStatus = 'Loading face model...';
  try {
    const vision = await Vision.FilesetResolver.forVisionTasks(
      'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.2/wasm');
    startHandTracking();
    faceDetector = await Vision.FaceDetector.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: 'https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite',
        delegate: 'CPU',
      },
      runningMode: 'VIDEO',
      minDetectionConfidence: faceMinConfidence,
    });
    detectFaces();
  } catch (error) {
    faceStatus = 'Face model could not load. Check your connection and browser console.';
    console.error('Could not start face detection:', error);
  }
}

function startHandTracking() {
  handStatus = 'Loading hand model...';
  try {
    // An inline worker keeps this sketch usable without another local file.
    const url = URL.createObjectURL(new Blob(
      [`(${handTrackingWorker.toString()})()`], { type: 'text/javascript' }));
    handWorker = new Worker(url);
    URL.revokeObjectURL(url);
    handWorker.onmessage = ({ data }) => {
      if (data.error) {
        stopHandTracking(new Error(data.error));
      } else if (data.ready) {
        handTrackingStats = { backend: data.backend };
        requestAnimationFrame(detectHands);
      } else {
        updateHands(data.hands);
        handBusy = false;
        handTrackingStats = { backend: data.backend, inferenceMs: data.inferenceMs };
        handStatus = hands.length ? `Hands detected: ${hands.length}` : 'Hand tracking ready — no hand detected';
      }
    };
    handWorker.onerror = event => stopHandTracking(new Error(event.message));
    handWorker.postMessage({ type: 'init' });
  } catch (error) {
    stopHandTracking(error);
  }
}

async function detectHands() {
  if (!handWorker) return;
  requestAnimationFrame(detectHands);
  // Only one frame may be in flight; never build up a queue of old camera frames.
  if (handBusy || video.elt.readyState < 2 ||
      video.elt.currentTime === lastHandDetectionTime) return;
  handBusy = true;
  lastHandDetectionTime = video.elt.currentTime;
  let frame;
  try {
    const size = Math.min(1, 480 / Math.max(video.elt.videoWidth, video.elt.videoHeight));
    frame = await createImageBitmap(video.elt, {
      resizeWidth: Math.max(1, Math.round(video.elt.videoWidth * size)),
      resizeHeight: Math.max(1, Math.round(video.elt.videoHeight * size)),
    });
    if (!handWorker) {
      frame.close();
      return;
    }
    handWorker.postMessage({ frame, timestamp: performance.now() }, [frame]);
  } catch (error) {
    frame?.close();
    stopHandTracking(error);
  }
}

function stopHandTracking(error) {
  handWorker?.terminate();
  handWorker = null;
  hands = [];
  handBusy = false;
  handStatus = 'Hand tracking failed. See the browser console.';
  console.error('Hand tracking failed:', error);
}

function handTrackingWorker() {
  let detector;
  let backend;
  self.onmessage = async ({ data }) => {
    try {
      if (data.type === 'init') {
        importScripts('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.2/vision_bundle.js');
        const vision = await Vision.FilesetResolver.forVisionTasks(
          'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.2/wasm');
        const options = {
          baseOptions: {
            modelAssetPath: 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
            delegate: 'GPU',
          },
          runningMode: 'VIDEO', numHands: 2,
          minHandDetectionConfidence: 0.6,
          minHandPresenceConfidence: 0.6,
          minTrackingConfidence: 0.6,
        };
        try {
          detector = await Vision.HandLandmarker.createFromOptions(vision, options);
          backend = 'GPU';
        } catch {
          options.baseOptions.delegate = 'CPU';
          detector = await Vision.HandLandmarker.createFromOptions(vision, options);
          backend = 'CPU';
        }
        self.postMessage({ ready: true, backend });
      } else {
        const start = performance.now();
        const result = detector.detectForVideo(data.frame, data.timestamp);
        self.postMessage({ backend, inferenceMs: performance.now() - start,
          hands: result.landmarks.map(landmarks => ({
            wrist: landmarks[0], thumb: landmarks[4], index: landmarks[8],
          })) });
      }
    } catch (error) {
      self.postMessage({ error: error.message });
    } finally {
      data.frame?.close();
    }
  };
}

function detectFaces() {
  try {
    // Only process new camera frames, independently of the artwork's draw loop.
    if (video.elt.readyState >= 2 && video.elt.currentTime !== lastDetectionTime) {
      lastDetectionTime = video.elt.currentTime;
      const { detections } = faceDetector.detectForVideo(video.elt, performance.now());
      updateFaceRegions(detections);
      const count = faceRegions.filter(region => region.visible).length;
      faceStatus = count ? `Faces detected: ${count}` : 'Face detection ready — no face confirmed';
    }
    setTimeout(detectFaces, 50);
  } catch (error) {
    faceRegions = [];
    faceStatus = 'Face detection failed. See the browser console for details.';
    console.error('Face detection failed:', error);
  }
}

function visibleRegions() {
  return [...regions, ...faceRegions.filter(region => region.visible)]
    .sort((a, b) => a.colorIndex - b.colorIndex);
}

function updateFaceRegions(faces) {
  const vw = video.elt.videoWidth;
  const vh = video.elt.videoHeight;
  if (!vw || !vh) return;
  const now = millis();
  faceRegions = faceRegions.filter(region => now - region.lastSeen < 750);
  const unmatched = new Set(faceRegions);
  faceRegions.forEach(region => { region.visible = false; });

  for (const face of faces) {
    if ((face.categories?.[0]?.score ?? 0) < faceMinConfidence) continue;
    const box = face.boundingBox;
    const x = constrain(box.originX / vw, 0, 1);
    const y = constrain(box.originY / vh, 0, 1);
    const w = constrain((box.originX + box.width) / vw, x, 1) - x;
    const h = constrain((box.originY + box.height) / vh, y, 1) - y;
    if (w <= 0 || h <= 0) continue;

    // Match nearby boxes rather than relying on detection array order.
    let match = null;
    let nearest = Math.max(w, h, 0.1);
    for (const region of unmatched) {
      const previous = region.target;
      const distance = Math.hypot(x + w / 2 - previous.x - previous.width / 2,
        y + h / 2 - previous.y - previous.height / 2);
      if (distance < nearest) {
        nearest = distance;
        match = region;
      }
    }
    if (!match) {
      match = { x, y, width: w, height: h,
        locked: true, effect: 0, colorIndex: nextRegionColor++ };
      faceRegions.push(match);
    }
    unmatched.delete(match);
    match.hits = (match.hits || 0) + 1;
    Object.assign(match, { target: { x, y, width: w, height: h },
      visible: match.hits >= faceConfirmFrames, lastSeen: now });
  }
  // A missed detection breaks the confirmation sequence.
  unmatched.forEach(region => { region.hits = 0; });
}

function smoothFaceRegions() {
  // Exponential smoothing on every rendered frame, independent of frame rate.
  const amount = 1 - Math.exp(-deltaTime / faceSmoothingMs);
  for (const region of faceRegions) {
    if (!region.visible) continue;
    for (const key of ['x', 'y', 'width', 'height']) {
      region[key] += (region.target[key] - region[key]) * amount;
    }
  }
}

function draw() {
  background(0);

  const view = getVideoView();
  if (!view) {
    drawFaceStatus();
    return;
  }

  smoothFaceRegions();
  push();
  translate(width, 0);
  scale(-1, 1);
  image(video, view.x, view.y, view.width, view.height);
  pop();

  const displayed = visibleRegions();
  displayed.forEach(region => distortRegion(region, view));
  displayed.forEach(region => drawRegion(region, region.colorIndex, view));
  if (dragStart) {
    drawRegion(makeRegion(dragStart, videoPoint(view)), nextRegionColor, view);
  }
  drawFingertips(view);
  drawFaceStatus();
}

function updateHands(detections) {
  const unmatched = new Set(hands);
  hands = detections.map(detection => {
    let match = null;
    let nearest = 0.35;
    for (const previous of unmatched) {
      const distance = Math.hypot(detection.wrist.x - previous.wrist.x,
        detection.wrist.y - previous.wrist.y);
      if (distance < nearest) {
        match = previous;
        nearest = distance;
      }
    }
    unmatched.delete(match);
    return { ...detection, id: match ? match.id : nextHandId++ };
  });
}

function drawFingertips(view) {
  push();
  stroke(0);
  strokeWeight(2);
  for (const hand of hands) {
    const { thumb, index, id } = hand;
    fill(`hsl(${Math.round(190 + id * 137.508) % 360}, 90%, 65%)`);
    const tx = view.x + (1 - thumb.x) * view.width;
    const ty = view.y + thumb.y * view.height;
    const ix = view.x + (1 - index.x) * view.width;
    const iy = view.y + index.y * view.height;
    triangle(tx, ty - 10, tx - 9, ty + 7, tx + 9, ty + 7);
    circle(ix, iy, 18);
  }
  pop();
}

function drawFaceStatus() {
  push();
  noStroke();
  textSize(14);
  fill(0, 180);
  rect(12, 12, Math.max(textWidth(faceStatus), textWidth(handStatus)) + 20, 52);
  fill(255);
  text(faceStatus, 22, 32);
  text(handStatus, 22, 52);
  pop();
}

function getVideoView() {
  const videoWidth = video.elt.videoWidth;
  const videoHeight = video.elt.videoHeight;
  if (!videoWidth || !videoHeight) return null;

  // Fill the canvas without stretching; its edges crop the excess.
  const scale = Math.max(width / videoWidth, height / videoHeight);
  const drawWidth = videoWidth * scale;
  const drawHeight = videoHeight * scale;
  return {
    x: (width - drawWidth) / 2,
    y: (height - drawHeight) / 2,
    width: drawWidth,
    height: drawHeight,
  };
}

// Store coordinates relative to the video so regions stay aligned on resize.
function videoPoint(view) {
  return {
    x: 1 - (constrain(mouseX, 0, width) - view.x) / view.width,
    y: (constrain(mouseY, 0, height) - view.y) / view.height,
  };
}

function makeRegion(start, end) {
  return {
    x: Math.min(start.x, end.x),
    y: Math.min(start.y, end.y),
    width: Math.abs(end.x - start.x),
    height: Math.abs(end.y - start.y),
  };
}

function distortRegion(region, view) {
  const x = Math.max(0, view.x + (1 - region.x - region.width) * view.width);
  const y = Math.max(0, view.y + region.y * view.height);
  const right = Math.min(width, view.x + (1 - region.x) * view.width);
  const bottom = Math.min(height, view.y + (region.y + region.height) * view.height);
  if (right <= x || bottom <= y) return;

  // Snapshot just this rectangle from the current frame, including earlier effects.
  // Reuse one buffer and account for the display's pixel density when copying.
  if (effectBuffer.width !== width || effectBuffer.height !== height) {
    effectBuffer.width = width;
    effectBuffer.height = height;
  }
  const sourceWidth = right - x;
  const sourceHeight = bottom - y;
  const density = pixelDensity();
  effectBuffer.getContext('2d').drawImage(drawingContext.canvas,
    x * density, y * density, sourceWidth * density, sourceHeight * density,
    0, 0, sourceWidth, sourceHeight);
  const effect = region.effect || 0;
  if (effect === 3) {
    // Shuffle sampled colors into static, preserving this region's palette.
    noiseContext.drawImage(effectBuffer, 0, 0, sourceWidth, sourceHeight, 0, 0, 64, 64);
    const noisePixels = noiseContext.getImageData(0, 0, 64, 64);
    const pixels = new Uint32Array(noisePixels.data.buffer);
    for (let i = pixels.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      const value = pixels[i];
      pixels[i] = pixels[j];
      pixels[j] = value;
    }
    noiseContext.putImageData(noisePixels, 0, 0);
    drawingContext.save();
    drawingContext.globalAlpha = 1;
    drawingContext.fillStyle = drawingContext.createPattern(noiseBuffer, 'repeat');
    drawingContext.fillRect(x, y, right - x, bottom - y);
    drawingContext.restore();
    return;
  }
  if (effect === 1) {
    // Enlarge tiny samples into mosaic tiles, with a bounded number of tiles.
    const tileSize = Math.max(12, (right - x) / 24, (bottom - y) / 24);
    drawingContext.save();
    drawingContext.imageSmoothingEnabled = false;
    for (let top = y; top < bottom; top += tileSize) {
      for (let left = x; left < right; left += tileSize) {
        const w = Math.min(tileSize, right - left);
        const h = Math.min(tileSize, bottom - top);
        const sx = constrain(left + w / 2 - x,
          0, sourceWidth - 1);
        const sy = constrain(top + h / 2 - y,
          0, sourceHeight - 1);
        drawingContext.drawImage(effectBuffer, sx, sy, 1, 1, left, top, w, h);
      }
    }
    drawingContext.restore();
    return;
  }
  if (effect === 2) {
    drawingContext.save();
    drawingContext.translate(x + right, 0);
    drawingContext.scale(-1, 1);
    drawingContext.drawImage(effectBuffer,
      0, 0, sourceWidth, sourceHeight,
      x, y, right - x, bottom - y);
    drawingContext.restore();
    return;
  }
  // A slight horizontal zoom leaves room for the ripple at the rectangle edges.
  const sampleWidth = sourceWidth * 0.9;
  const center = sourceWidth / 2;
  const time = millis() / 1000;
  const stripHeight = Math.max(2, (bottom - y) / 80);

  for (let top = y; top < bottom; top += stripHeight) {
    const bandHeight = Math.min(stripHeight, bottom - top);
    const phase = (top - y) / (bottom - y) * Math.PI * 6;
    const wave = Math.sin(phase - time * 3 + region.colorIndex);
    const sampleX = constrain(center - sampleWidth / 2 + wave * sourceWidth * 0.025,
      0, sourceWidth - sampleWidth);
    const sampleY = top - y;
    const sampleHeight = bandHeight;
    drawingContext.drawImage(effectBuffer,
      sampleX, sampleY, sampleWidth, sampleHeight,
      x, top, right - x, bandHeight);
  }
}

function drawRegion(region, index, view) {
  const hue = Math.round(index * 137.508) % 360;
  if (region.locked) {
    stroke(255);
    noFill();
  } else {
    stroke(`hsl(${hue}, 90%, 60%)`);
    fill(`hsla(${hue}, 90%, 60%, 0.15)`);
  }
  strokeWeight(2);
  rect(view.x + (1 - region.x - region.width) * view.width, view.y + region.y * view.height,
    region.width * view.width, region.height * view.height);
}

function mousePressed() {
  const view = getVideoView();
  if (mouseButton !== LEFT || !view ||
      mouseX < 0 || mouseX >= width || mouseY < 0 || mouseY >= height) return;
  const point = videoPoint(view);
  const targets = visibleRegions().reverse().filter(region =>
    point.x >= region.x && point.x <= region.x + region.width &&
    point.y >= region.y && point.y <= region.y + region.height);
  const target = targets[0];
  const editTarget = targets.find(region => !region.locked);
  let count = 1;
  if (pendingClick) {
    const repeat = target === pendingClick.target &&
      millis() - pendingClick.time <= clickDelay &&
      Math.hypot(mouseX - pendingClick.x, mouseY - pendingClick.y) < 8;
    if (repeat) {
      count = pendingClick.count + 1;
      clearTimeout(pendingClick.timer);
      pendingClick = null;
    } else {
      finishClick();
    }
  }
  interaction = { point, target, editTarget, count, x: mouseX, y: mouseY,
    originalX: editTarget?.x, originalY: editTarget?.y, moved: false };
  dragStart = count === 1 && !target?.locked ? point : null;
  return false;
}

function mouseDragged() {
  if (!interaction) return;
  if (Math.hypot(mouseX - interaction.x, mouseY - interaction.y) >= 3) {
    interaction.moved = true;
  }
  const view = getVideoView();
  if (view && interaction.count === 2 && interaction.editTarget && interaction.moved) {
    const point = videoPoint(view);
    const target = interaction.editTarget;
    target.x = constrain(interaction.originalX + point.x - interaction.point.x,
      0, 1 - target.width);
    target.y = constrain(interaction.originalY + point.y - interaction.point.y,
      0, 1 - target.height);
  }
  return false;
}

function finishClick() {
  if (!pendingClick) return;
  clearTimeout(pendingClick.timer);
  if (pendingClick.count === 1 &&
      [...regions, ...faceRegions].includes(pendingClick.target)) {
    pendingClick.target.effect = ((pendingClick.target.effect || 0) + 1) % 4;
  }
  pendingClick = null;
}

function mouseReleased() {
  if (!interaction) return;
  mouseDragged();
  const view = getVideoView();
  if (view) {
    const end = videoPoint(view);
    const region = makeRegion(interaction.point, end);
    const dragWidth = region.width * view.width;
    const dragHeight = region.height * view.height;
    if (interaction.count === 1 && !interaction.target?.locked &&
        dragWidth >= 3 && dragHeight >= 3) {
      region.colorIndex = nextRegionColor++;
      region.effect = 0;
      regions.push(region);
    } else if (!interaction.moved && interaction.target &&
        mouseX >= 0 && mouseX < width && mouseY >= 0 && mouseY < height) {
      if (interaction.count === 3) {
        if (interaction.editTarget) {
          regions.splice(regions.indexOf(interaction.editTarget), 1);
        }
      } else {
        pendingClick = { target: interaction.target, count: interaction.count,
          x: mouseX, y: mouseY, time: millis(),
          timer: setTimeout(finishClick, clickDelay) };
      }
    }
  }
  interaction = null;
  dragStart = null;
  return false;
}

function windowResized() {
  interaction = null;
  dragStart = null;
  resizeCanvas(windowWidth, windowHeight);
}
