let video;
let regions = [];
let dragStart = null;
let nextRegionColor = 0;
let interaction = null;
let pendingClick = null;
const clickDelay = 400;

function setup() {
  createCanvas(windowWidth, windowHeight);
  video = createCapture(VIDEO);
  video.hide();
  cursor('crosshair');
}

function draw() {
  background(0);

  const view = getVideoView();
  if (!view) return;

  image(video, view.x, view.y, view.width, view.height);

  regions.forEach(region => distortRegion(region, view));
  regions.forEach(region => drawRegion(region, region.colorIndex, view));
  if (dragStart) {
    drawRegion(makeRegion(dragStart, videoPoint(view)), nextRegionColor, view);
  }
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
    x: (constrain(mouseX, 0, width) - view.x) / view.width,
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
  const x = Math.max(0, view.x + region.x * view.width);
  const y = Math.max(0, view.y + region.y * view.height);
  const right = Math.min(width, view.x + (region.x + region.width) * view.width);
  const bottom = Math.min(height, view.y + (region.y + region.height) * view.height);
  if (right <= x || bottom <= y) return;

  const sourceWidth = video.elt.videoWidth;
  const sourceHeight = video.elt.videoHeight;
  const effect = region.effect || 0;
  if (effect === 1) {
    // Enlarge tiny samples into mosaic tiles, with a bounded number of tiles.
    const tileSize = Math.max(12, (right - x) / 24, (bottom - y) / 24);
    drawingContext.save();
    drawingContext.imageSmoothingEnabled = false;
    for (let top = y; top < bottom; top += tileSize) {
      for (let left = x; left < right; left += tileSize) {
        const w = Math.min(tileSize, right - left);
        const h = Math.min(tileSize, bottom - top);
        const sx = constrain((left + w / 2 - view.x) / view.width * sourceWidth,
          0, sourceWidth - 1);
        const sy = constrain((top + h / 2 - view.y) / view.height * sourceHeight,
          0, sourceHeight - 1);
        drawingContext.drawImage(video.elt, sx, sy, 1, 1, left, top, w, h);
      }
    }
    drawingContext.restore();
    return;
  }
  if (effect === 2) {
    drawingContext.save();
    drawingContext.translate(x + right, 0);
    drawingContext.scale(-1, 1);
    drawingContext.drawImage(video.elt,
      (x - view.x) / view.width * sourceWidth,
      (y - view.y) / view.height * sourceHeight,
      (right - x) / view.width * sourceWidth,
      (bottom - y) / view.height * sourceHeight,
      x, y, right - x, bottom - y);
    drawingContext.restore();
    return;
  }
  // A slight horizontal zoom leaves room for the ripple at the camera edges.
  const sampleWidth = (right - x) / view.width * sourceWidth * 0.9;
  const center = (x - view.x + (right - x) / 2) / view.width * sourceWidth;
  const time = millis() / 1000;
  const stripHeight = Math.max(2, (bottom - y) / 80);

  for (let top = y; top < bottom; top += stripHeight) {
    const bandHeight = Math.min(stripHeight, bottom - top);
    const phase = (top - y) / (bottom - y) * Math.PI * 6;
    const wave = Math.sin(phase - time * 3 + region.colorIndex);
    const sampleX = constrain(center - sampleWidth / 2 + wave * sourceWidth * 0.025,
      0, sourceWidth - sampleWidth);
    const sampleY = (top - view.y) / view.height * sourceHeight;
    const sampleHeight = bandHeight / view.height * sourceHeight;
    drawingContext.drawImage(video.elt,
      sampleX, sampleY, sampleWidth, sampleHeight,
      x, top, right - x, bandHeight);
  }
}

function drawRegion(region, index, view) {
  const hue = Math.round(index * 137.508) % 360;
  stroke(`hsl(${hue}, 90%, 60%)`);
  strokeWeight(2);
  fill(`hsla(${hue}, 90%, 60%, 0.15)`);
  rect(view.x + region.x * view.width, view.y + region.y * view.height,
    region.width * view.width, region.height * view.height);
}

function mousePressed() {
  const view = getVideoView();
  if (mouseButton !== LEFT || !view ||
      mouseX < 0 || mouseX >= width || mouseY < 0 || mouseY >= height) return;
  const point = videoPoint(view);
  const target = [...regions].reverse().find(region =>
    point.x >= region.x && point.x <= region.x + region.width &&
    point.y >= region.y && point.y <= region.y + region.height);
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
  interaction = { point, target, count, x: mouseX, y: mouseY,
    originalX: target?.x, originalY: target?.y, moved: false };
  dragStart = count === 1 ? point : null;
  return false;
}

function mouseDragged() {
  if (!interaction) return;
  if (Math.hypot(mouseX - interaction.x, mouseY - interaction.y) >= 3) {
    interaction.moved = true;
  }
  const view = getVideoView();
  if (view && interaction.count === 2 && interaction.target && interaction.moved) {
    const point = videoPoint(view);
    const target = interaction.target;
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
  if (pendingClick.count === 1 && regions.includes(pendingClick.target)) {
    pendingClick.target.effect = ((pendingClick.target.effect || 0) + 1) % 3;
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
    if (interaction.count === 1 && dragWidth >= 3 && dragHeight >= 3) {
      region.colorIndex = nextRegionColor++;
      region.effect = 0;
      regions.push(region);
    } else if (!interaction.moved && interaction.target &&
        mouseX >= 0 && mouseX < width && mouseY >= 0 && mouseY < height) {
      if (interaction.count === 3) {
        regions.splice(regions.indexOf(interaction.target), 1);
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
