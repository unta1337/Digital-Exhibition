let video;
let mosaicBuffer;
let mosaicContext;
let noiseBuffer;
let noiseContext;
let pixelSortBuffer;
let pixelSortContext;
let faceWorker;
let faceBusy = false;
let faceReady = false;
let handReady = false;
let faceTrackingStats = null;
let lastFaceRequestTime = -Infinity;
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
let showDebug = false;
let nextRegionColor = 0;
const mousePointer = createPointer('mouse');
const faceSmoothingMs = 90; // Higher values are smoother but follow more slowly.
const faceMinConfidence = 0.8;
const faceConfirmFrames = 3;
const handSmoothingMs = 45;
const pinchCloseRatio = 0.35;
const pinchOpenRatio = 0.55;
const resetHoldMs = 3000;
let resetHold = null;
let resetButtonVisible = false;
let resetFeedbackUntil = 0;

function setup() {
  createCanvas(windowWidth, windowHeight);
  mosaicBuffer = document.createElement('canvas');
  mosaicContext = mosaicBuffer.getContext('2d');
  noiseBuffer = document.createElement('canvas');
  noiseBuffer.width = noiseBuffer.height = 64;
  noiseContext = noiseBuffer.getContext('2d', { willReadFrequently: true });
  noiseContext.imageSmoothingEnabled = false;
  pixelSortBuffer = document.createElement('canvas');
  pixelSortContext = pixelSortBuffer.getContext('2d', { willReadFrequently: true });
  video = createCapture(VIDEO, startFaceTracking);
  video.hide();
  cursor('crosshair');
  window.addEventListener('blur', () => { resetHold = null; });
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) resetHold = null;
  });
}

function createTrackingWorker() {
  const url = URL.createObjectURL(new Blob(
    [`(${trackingWorker.toString()})()`], { type: 'text/javascript' }));
  try {
    return new Worker(url);
  } finally {
    URL.revokeObjectURL(url);
  }
}

function startFaceTracking() {
  // Camera metadata can change more than once; keep one model and one loop.
  if (faceTrackingStarted) return;
  faceTrackingStarted = true;
  faceStatus = 'Loading face model...';
  startHandTracking();
  try {
    faceWorker = createTrackingWorker();
    faceWorker.onmessage = ({ data }) => {
      if (data.error) {
        stopFaceTracking(new Error(data.error));
      } else if (data.ready) {
        faceReady = true;
        requestAnimationFrame(detectFaces);
      } else {
        faceBusy = false;
        faceTrackingStats = { inferenceMs: data.inferenceMs };
        updateFaceRegions(data.detections, data.width, data.height);
        const count = faceRegions.filter(region => region.visible).length;
        faceStatus = count ? `Faces detected: ${count}` : 'Face detection ready — no face confirmed';
      }
    };
    faceWorker.onerror = event => stopFaceTracking(new Error(event.message));
    faceWorker.postMessage({ type: 'init', kind: 'face', confidence: faceMinConfidence });
  } catch (error) {
    stopFaceTracking(error);
  }
}

function stopFaceTracking(error) {
  faceWorker?.terminate();
  faceWorker = null;
  faceReady = false;
  faceBusy = false;
  faceRegions = [];
  faceStatus = 'Face detection failed. See the browser console for details.';
  console.error('Face detection failed:', error);
}

function startHandTracking() {
  handStatus = 'Loading hand model...';
  try {
    // An inline worker keeps this sketch usable without another local file.
    handWorker = createTrackingWorker();
    handWorker.onmessage = ({ data }) => {
      if (data.error) {
        stopHandTracking(new Error(data.error));
      } else if (data.ready) {
        handReady = true;
        handTrackingStats = { backend: data.backend };
        requestAnimationFrame(detectHands);
      } else {
        updateHands(data.hands);
        handBusy = false;
        handTrackingStats = { backend: data.backend, inferenceMs: data.inferenceMs };
        const count = hands.filter(hand => hand.visible).length;
        handStatus = count ? `Hands detected: ${count}` : 'Hand tracking ready — no hand detected';
      }
    };
    handWorker.onerror = event => stopHandTracking(new Error(event.message));
    handWorker.postMessage({ type: 'init', kind: 'hand' });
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
  handReady = false;
  hands.forEach(hand => cancelPointer(hand.pointer));
  hands = [];
  handBusy = false;
  handStatus = 'Hand tracking failed. See the browser console.';
  console.error('Hand tracking failed:', error);
}

function trackingWorker() {
  let detector;
  let backend;
  let kind;
  self.onmessage = async ({ data }) => {
    try {
      if (data.type === 'init') {
        kind = data.kind;
        importScripts('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.2/vision_bundle.js');
        const vision = await Vision.FilesetResolver.forVisionTasks(
          'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.2/wasm');
        if (kind === 'face') {
          detector = await Vision.FaceDetector.createFromOptions(vision, {
            baseOptions: {
              modelAssetPath: 'https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite',
              delegate: 'CPU',
            },
            runningMode: 'VIDEO', minDetectionConfidence: data.confidence,
          });
          self.postMessage({ ready: true });
          return;
        }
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
        if (kind === 'face') {
          self.postMessage({ detections: result.detections,
            width: data.frame.width, height: data.frame.height,
            inferenceMs: performance.now() - start });
          return;
        }
        self.postMessage({ backend, inferenceMs: performance.now() - start,
          hands: result.landmarks.map(landmarks => ({
            wrist: landmarks[0], palm: landmarks[9],
            thumb: landmarks[4], index: landmarks[8],
          })) });
      }
    } catch (error) {
      self.postMessage({ error: error.message });
    } finally {
      data.frame?.close();
    }
  };
}

async function detectFaces() {
  if (!faceWorker) return;
  requestAnimationFrame(detectFaces);
  if (faceBusy || video.elt.readyState < 2 ||
      video.elt.currentTime === lastDetectionTime ||
      performance.now() - lastFaceRequestTime < 50) return;
  faceBusy = true;
  lastDetectionTime = video.elt.currentTime;
  lastFaceRequestTime = performance.now();
  let frame;
  try {
    const size = Math.min(1, 640 / Math.max(video.elt.videoWidth, video.elt.videoHeight));
    frame = await createImageBitmap(video.elt, {
      resizeWidth: Math.max(1, Math.round(video.elt.videoWidth * size)),
      resizeHeight: Math.max(1, Math.round(video.elt.videoHeight * size)),
    });
    if (!faceWorker) {
      frame.close();
      return;
    }
    faceWorker.postMessage({ frame, timestamp: performance.now() }, [frame]);
  } catch (error) {
    frame?.close();
    stopFaceTracking(error);
  }
}

function visibleRegions() {
  return [...regions, ...faceRegions.filter(region => region.visible)]
    .sort((a, b) => a.colorIndex - b.colorIndex);
}

function updateFaceRegions(faces, vw = video.elt.videoWidth, vh = video.elt.videoHeight) {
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
  const view = getVideoView();
  if (!view || video.elt.readyState < 2 || !faceReady || !handReady ||
      !faceTrackingStats || !Number.isFinite(handTrackingStats?.inferenceMs)) {
    resetButtonVisible = false;
    drawLoadingScreen();
    return;
  }

  resetButtonVisible = true;
  smoothFaceRegions();
  smoothHandPointers();
  push();
  translate(width, 0);
  scale(-1, 1);
  // Draw the video directly, avoiding p5's extra intermediate video canvas.
  drawingContext.drawImage(video.elt, view.x, view.y, view.width, view.height);
  pop();

  const displayed = visibleRegions();
  displayed.forEach(region => distortRegion(region, view));
  displayed.forEach(region => drawRegion(region, region.colorIndex, view));
  for (const pointer of [mousePointer, ...hands.filter(hand => hand.visible).map(hand => hand.pointer)]) {
    if (pointer.dragStart) {
      drawRegion(makeRegion(pointer.dragStart, videoPoint(view, pointer)), nextRegionColor, view);
    }
  }
  drawFingertips(view);
  if (showDebug) drawFaceStatus();
  drawResetButton();
}

function resetButtonBounds() {
  const diameter = Math.min(128, Math.max(0, Math.min(width, height) - 40));
  return { x: width - diameter - 20, y: 20, width: diameter, height: diameter };
}

function overResetButton(pointer) {
  const bounds = resetButtonBounds();
  return resetButtonVisible && Math.hypot(
    pointer.x - bounds.x - bounds.width / 2,
    pointer.y - bounds.y - bounds.height / 2) <= bounds.width / 2;
}

function resetConfiguration() {
  regions = [];
  faceRegions.forEach(region => { region.effect = 0; });
  showDebug = false;
  cancelPointer(mousePointer);
  hands.forEach(hand => cancelPointer(hand.pointer));
  nextRegionColor = faceRegions.reduce((next, region) => Math.max(next, region.colorIndex + 1), 0);
}

function drawResetButton() {
  if (resetHold && (!overResetButton(resetHold.pointer) ||
      (resetHold.pointer !== mousePointer &&
        !hands.some(hand => hand.visible && hand.pointer === resetHold.pointer)))) {
    resetHold = null;
  }
  const progress = resetHold ? Math.min(1, (millis() - resetHold.startedAt) / resetHoldMs) : 0;
  if (progress === 1) {
    resetConfiguration();
    resetFeedbackUntil = millis() + 1200;
  }
  const bounds = resetButtonBounds();
  const cx = bounds.x + bounds.width / 2;
  const cy = bounds.y + bounds.height / 2;
  push();
  noStroke();
  fill(20, 24, 30, 225);
  circle(cx, cy, bounds.width);
  noFill();
  strokeWeight(5);
  stroke(255, 35);
  circle(cx, cy, bounds.width - 12);
  if (progress > 0) {
    stroke(100, 230, 170);
    arc(cx, cy, bounds.width - 12, bounds.height - 12,
      -Math.PI / 2, -Math.PI / 2 + progress * Math.PI * 2);
  }
  noStroke();
  fill(255);
  textSize(16);
  textLeading(20);
  textAlign(CENTER, CENTER);
  const label = millis() < resetFeedbackUntil ? 'Reset\ncomplete' :
    resetHold ? `Reset in\n${Math.ceil((1 - progress) * 3)}s` : 'Reset\nHold 3s';
  text(label, cx, cy);
  pop();
}

function drawLoadingScreen() {
  background('#00b140');
  push();
  noStroke();
  fill(255);
  textAlign(CENTER, CENTER);
  textSize(24);
  text('Loading...', width / 2, height / 2);
  pop();
}

function updateHands(detections) {
  const now = millis();
  const unmatched = new Set(hands);
  hands = detections.map(detection => {
    let match = null;
    let nearest = 0.35;
    for (const previous of unmatched) {
      if (!previous.visible && now - previous.lastSeen > 250) continue;
      const distance = Math.hypot(detection.wrist.x - previous.wrist.x,
        detection.wrist.y - previous.wrist.y);
      if (distance < nearest) {
        match = previous;
        nearest = distance;
      }
    }
    unmatched.delete(match);
    const id = match ? match.id : nextHandId++;
    const hand = { ...detection, id, visible: true, lastSeen: now,
      pointer: match ? match.pointer : createPointer(`hand-${id}`, true),
      pinched: match ? match.pinched : false,
      display: match ? match.display : Object.fromEntries(
        ['thumb', 'index', 'wrist', 'palm'].map(key => [key, { ...detection[key] }])) };
    return hand;
  });
  unmatched.forEach(hand => {
    if (now - hand.lastSeen <= 250) {
      // A brief tracking miss should not reset a pinch or multi-click sequence.
      hand.visible = false;
      hands.push(hand);
    } else {
      cancelPointer(hand.pointer);
    }
  });
}

function smoothHandPointers() {
  const amount = 1 - Math.exp(-deltaTime / handSmoothingMs);
  for (const hand of hands) {
    if (!hand.visible) continue;
    for (const key of ['thumb', 'index', 'wrist', 'palm']) {
      for (const axis of ['x', 'y']) {
        hand.display[key][axis] += (hand[key][axis] - hand.display[key][axis]) * amount;
      }
    }
    updateHandPointer(hand);
  }
}

function handPalmPixels(hand) {
  const { wrist, palm } = hand.display;
  return Math.max(1, Math.hypot((wrist.x - palm.x) * video.elt.videoWidth,
    (wrist.y - palm.y) * video.elt.videoHeight));
}

function pinchRadius(hand, view) {
  return handPalmPixels(hand) * view.width / video.elt.videoWidth *
    (hand.pinched ? pinchOpenRatio : pinchCloseRatio);
}

function createPointer(id, isHand = false) {
  return { id, x: 0, y: 0, interaction: null, pendingClick: null, dragStart: null,
    dragThreshold: isHand ? 18 : 3, dragDelay: isHand ? 160 : 0,
    clickTolerance: isHand ? 60 : 8, clickDelay: isHand ? 900 : 400 };
}

function cancelPointer(pointer) {
  if (resetHold?.pointer === pointer) resetHold = null;
  pointer.uiPress = false;
  pointer.interaction = null;
  pointer.dragStart = null;
  if (pointer.pendingClick) clearTimeout(pointer.pendingClick.timer);
  pointer.pendingClick = null;
}

function updateHandPointer(hand) {
  const view = getVideoView();
  if (!view) return;
  const pointer = hand.pointer;
  const { thumb, index } = hand.display;
  const previousX = pointer.x;
  const previousY = pointer.y;
  pointer.x = view.x + (1 - thumb.x) * view.width;
  pointer.y = view.y + thumb.y * view.height;
  // Use hand translation to distinguish a drag from opening/closing the fingers.
  pointer.motionX = view.x + (1 - hand.display.wrist.x) * view.width;
  pointer.motionY = view.y + hand.display.wrist.y * view.height;
  const distance = (a, b) => Math.hypot(
    (a.x - b.x) * video.elt.videoWidth, (a.y - b.y) * video.elt.videoHeight);
  const palmPixels = handPalmPixels(hand);
  const palmSize = palmPixels * view.width / video.elt.videoWidth;
  pointer.dragThreshold = Math.max(18, palmSize * 0.25);
  pointer.clickTolerance = Math.max(60, palmSize * 0.8);
  // Relative to palm size, with separate close/open thresholds to prevent chatter.
  const gap = distance(thumb, index) / palmPixels;
  const pinched = gap < (hand.pinched ? pinchOpenRatio : pinchCloseRatio);
  if (pinched && !hand.pinched) pointerPressed(pointer);
  else if (pinched) pointerDragged(pointer);
  else if (hand.pinched) {
    // Opening the fingers must not turn a stationary pinch into a drag.
    const { x, y } = pointer;
    pointer.x = previousX;
    pointer.y = previousY;
    pointerReleased(pointer);
    pointer.x = x;
    pointer.y = y;
  }
  hand.pinched = pinched;
}

function drawFingertips(view) {
  push();
  stroke(0);
  strokeWeight(2);
  for (const hand of hands) {
    if (!hand.visible) continue;
    const { thumb, index } = hand.display;
    const hue = Math.round(190 + hand.id * 137.508) % 360;
    const color = `hsl(${hue}, 90%, 65%)`;
    const tx = view.x + (1 - thumb.x) * view.width;
    const ty = view.y + thumb.y * view.height;
    const ix = view.x + (1 - index.x) * view.width;
    const iy = view.y + index.y * view.height;
    noStroke();
    fill(`hsla(${hue}, 90%, 65%, 0.18)`);
    circle(tx, ty, pinchRadius(hand, view) * 2);
    fill(color);
    stroke(0);
    const size = hand.pinched ? 1.4 : 1;
    triangle(tx, ty - 10 * size, tx - 9 * size, ty + 7 * size,
      tx + 9 * size, ty + 7 * size);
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
function videoPoint(view, pointer = { x: mouseX, y: mouseY }) {
  return {
    x: 1 - (constrain(pointer.x, 0, width) - view.x) / view.width,
    y: (constrain(pointer.y, 0, height) - view.y) / view.height,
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

function sortPixelRows(image) {
  const pixels = new Uint32Array(image.data.buffer, image.data.byteOffset, image.width * image.height);
  const row = new Uint32Array(image.width);
  const brightness = new Uint8Array(image.width);
  const counts = new Uint32Array(256);
  const offsets = new Uint32Array(256);
  for (let y = 0; y < image.height; y++) {
    counts.fill(0);
    const start = y * image.width;
    for (let x = 0; x < image.width; x++) {
      const i = (start + x) * 4;
      const value = (54 * image.data[i] + 183 * image.data[i + 1] + 19 * image.data[i + 2]) >> 8;
      brightness[x] = value;
      counts[value]++;
    }
    let offset = 0;
    for (let value = 0; value < 256; value++) {
      offsets[value] = offset;
      offset += counts[value];
    }
    for (let x = 0; x < image.width; x++) row[offsets[brightness[x]]++] = pixels[start + x];
    pixels.set(row, start);
  }
}

function stretchSortedRows(image) {
  const pixels = new Uint32Array(image.data.buffer, image.data.byteOffset, image.width * image.height);
  const row = new Uint32Array(image.width);
  const samples = new Uint16Array(image.width);
  for (let x = 0; x < image.width; x++) {
    const remaining = 1 - x / Math.max(1, image.width - 1);
    // Give the brightest colors more space, creating long horizontal streaks.
    samples[x] = Math.round((1 - remaining * remaining * remaining) * (image.width - 1));
  }
  for (let y = 0; y < image.height; y++) {
    const start = y * image.width;
    row.set(pixels.subarray(start, start + image.width));
    for (let x = 0; x < image.width; x++) {
      pixels[start + x] = row[samples[x]];
    }
  }
}

function distortRegion(region, view) {
  const x = Math.max(0, view.x + (1 - region.x - region.width) * view.width);
  const y = Math.max(0, view.y + region.y * view.height);
  const right = Math.min(width, view.x + (1 - region.x) * view.width);
  const bottom = Math.min(height, view.y + (region.y + region.height) * view.height);
  if (right <= x || bottom <= y) return;

  const sourceWidth = right - x;
  const sourceHeight = bottom - y;
  const density = pixelDensity();
  const effect = region.effect || 0;
  if (effect === 0) {
    // Mosaic first: sort one sample per block, rather than every displayed pixel.
    const blockSize = Math.max(6, sourceWidth / 96, sourceHeight / 96);
    const sampleWidth = Math.max(1, Math.ceil(sourceWidth / blockSize));
    const sampleHeight = Math.max(1, Math.ceil(sourceHeight / blockSize));
    if (pixelSortBuffer.width !== sampleWidth) pixelSortBuffer.width = sampleWidth;
    if (pixelSortBuffer.height !== sampleHeight) pixelSortBuffer.height = sampleHeight;
    pixelSortContext.imageSmoothingEnabled = false;
    pixelSortContext.drawImage(drawingContext.canvas,
      x * density, y * density, sourceWidth * density, sourceHeight * density,
      0, 0, sampleWidth, sampleHeight);
    const image = pixelSortContext.getImageData(0, 0, sampleWidth, sampleHeight);
    sortPixelRows(image);
    stretchSortedRows(image);
    pixelSortContext.putImageData(image, 0, 0);
    drawingContext.save();
    drawingContext.imageSmoothingEnabled = false;
    drawingContext.drawImage(pixelSortBuffer, x, y, sourceWidth, sourceHeight);
    drawingContext.restore();
    return;
  }
  if (effect === 3) {
    // Shuffle sampled colors into static, preserving this region's palette.
    noiseContext.drawImage(drawingContext.canvas,
      x * density, y * density, sourceWidth * density, sourceHeight * density,
      0, 0, 64, 64);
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
    // Downsample once, then enlarge without interpolation instead of drawing every tile.
    const tileSize = Math.max(12, sourceWidth / 24, sourceHeight / 24);
    const columns = Math.ceil(sourceWidth / tileSize);
    const rows = Math.ceil(sourceHeight / tileSize);
    if (mosaicBuffer.width !== columns) mosaicBuffer.width = columns;
    if (mosaicBuffer.height !== rows) mosaicBuffer.height = rows;
    mosaicContext.imageSmoothingEnabled = false;
    mosaicContext.drawImage(drawingContext.canvas,
      x * density, y * density, sourceWidth * density, sourceHeight * density,
      0, 0, columns, rows);
    drawingContext.save();
    drawingContext.imageSmoothingEnabled = false;
    drawingContext.drawImage(mosaicBuffer, x, y, sourceWidth, sourceHeight);
    drawingContext.restore();
    return;
  }
  if (effect === 2) {
    // A single canvas draw snapshots its source before writing, including on overlap.
    drawingContext.save();
    drawingContext.translate(x + right, 0);
    drawingContext.scale(-1, 1);
    drawingContext.drawImage(drawingContext.canvas,
      x * density, y * density, sourceWidth * density, sourceHeight * density,
      x, y, sourceWidth, sourceHeight);
    drawingContext.restore();
    return;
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
  if (mouseButton !== LEFT) return;
  mousePointer.x = mouseX;
  mousePointer.y = mouseY;
  return pointerPressed(mousePointer);
}

function mouseDragged() {
  mousePointer.x = mouseX;
  mousePointer.y = mouseY;
  return pointerDragged(mousePointer);
}

function mouseReleased() {
  mousePointer.x = mouseX;
  mousePointer.y = mouseY;
  return pointerReleased(mousePointer);
}

function pointerPressed(pointer) {
  if (overResetButton(pointer)) {
    cancelPointer(pointer);
    pointer.uiPress = true;
    if (!resetHold) resetHold = { pointer, startedAt: millis() };
    return false;
  }
  const view = getVideoView();
  if (!view ||
      pointer.x < 0 || pointer.x >= width || pointer.y < 0 || pointer.y >= height) return;
  const point = videoPoint(view, pointer);
  const targets = visibleRegions().reverse().filter(region =>
    point.x >= region.x && point.x <= region.x + region.width &&
    point.y >= region.y && point.y <= region.y + region.height);
  const target = targets[0];
  const editTarget = targets.find(region => !region.locked);
  let count = 1;
  if (pointer.pendingClick) {
    const repeat = target === pointer.pendingClick.target &&
      millis() - pointer.pendingClick.time <= pointer.clickDelay &&
      Math.hypot(pointer.x - pointer.pendingClick.x, pointer.y - pointer.pendingClick.y) < pointer.clickTolerance;
    if (repeat) {
      count = pointer.pendingClick.count + 1;
      clearTimeout(pointer.pendingClick.timer);
      pointer.pendingClick = null;
    } else {
      finishClick(pointer);
    }
  }
  pointer.interaction = { point, target, editTarget, count, x: pointer.x, y: pointer.y,
    motionX: pointer.motionX ?? pointer.x, motionY: pointer.motionY ?? pointer.y,
    originalX: editTarget?.x, originalY: editTarget?.y, moved: false, pressedAt: millis() };
  pointer.dragStart = count === 1 && !target?.locked ? point : null;
  return false;
}

function pointerDragged(pointer) {
  if (pointer.uiPress) {
    if (resetHold?.pointer === pointer && !overResetButton(pointer)) resetHold = null;
    return false;
  }
  if (!pointer.interaction) return;
  if (millis() - pointer.interaction.pressedAt >= pointer.dragDelay &&
      Math.hypot((pointer.motionX ?? pointer.x) - pointer.interaction.motionX,
        (pointer.motionY ?? pointer.y) - pointer.interaction.motionY) >= pointer.dragThreshold) {
    pointer.interaction.moved = true;
  }
  const view = getVideoView();
  if (view && pointer.interaction.count === 2 && pointer.interaction.editTarget && pointer.interaction.moved) {
    const point = videoPoint(view, pointer);
    const target = pointer.interaction.editTarget;
    target.x = constrain(pointer.interaction.originalX + point.x - pointer.interaction.point.x,
      0, 1 - target.width);
    target.y = constrain(pointer.interaction.originalY + point.y - pointer.interaction.point.y,
      0, 1 - target.height);
  }
  return false;
}

function finishClick(pointer = mousePointer) {
  if (!pointer.pendingClick) return;
  clearTimeout(pointer.pendingClick.timer);
  if (pointer.pendingClick.count === 1 &&
      [...regions, ...faceRegions].includes(pointer.pendingClick.target)) {
    pointer.pendingClick.target.effect = ((pointer.pendingClick.target.effect || 0) + 1) % 4;
  }
  pointer.pendingClick = null;
}

function pointerReleased(pointer) {
  if (pointer.uiPress) {
    if (resetHold?.pointer === pointer) resetHold = null;
    pointer.uiPress = false;
    return false;
  }
  if (!pointer.interaction) return;
  pointerDragged(pointer);
  const view = getVideoView();
  if (view) {
    const end = videoPoint(view, pointer);
    const region = makeRegion(pointer.interaction.point, end);
    const dragWidth = region.width * view.width;
    const dragHeight = region.height * view.height;
    if (pointer.interaction.count === 1 && !pointer.interaction.target?.locked &&
        pointer.interaction.moved && dragWidth >= 3 && dragHeight >= 3) {
      region.colorIndex = nextRegionColor++;
      region.effect = 0;
      regions.push(region);
    } else if (!pointer.interaction.moved && pointer.interaction.target &&
        pointer.x >= 0 && pointer.x < width && pointer.y >= 0 && pointer.y < height) {
      if (pointer.interaction.count === 3) {
        if (pointer.interaction.editTarget) {
          const index = regions.indexOf(pointer.interaction.editTarget);
          if (index >= 0) regions.splice(index, 1);
        }
      } else {
        pointer.pendingClick = { target: pointer.interaction.target, count: pointer.interaction.count,
          x: pointer.x, y: pointer.y, time: millis(),
          timer: setTimeout(() => finishClick(pointer), pointer.clickDelay) };
      }
    }
  }
  pointer.interaction = null;
  pointer.dragStart = null;
  return false;
}

function keyPressed(event) {
  if (event?.repeat) return;
  if (key.toLowerCase() === 'd') showDebug = !showDebug;
  if (key.toLowerCase() === 'q') {
    regions = [];
    cancelPointer(mousePointer);
    hands.forEach(hand => cancelPointer(hand.pointer));
  }
}

function windowResized() {
  cancelPointer(mousePointer);
  hands.forEach(hand => cancelPointer(hand.pointer));
  resizeCanvas(windowWidth, windowHeight);
}
