let k = 3;
let n = 100;
let points = [];

let clusters = [];
let colors = [];

let centroids = [];

function setup() {
  createCanvas(windowWidth, windowHeight);
  frameRate(60);
  
  for (let i = 0; i < n; i++) {
    points.push(createVector(random(width), random(height)));
  }
  
  for (let i = 0; i < n; i++) {
    clusters.push(i);
  }
  clusters.sort(() => random(0, 1) < 0.5);
  for (let i = 0; i < k; i++) {
    clusters.push([]);
    for (let j = 0; j < n / k; j++) {
      if (Array.isArray(clusters[0])) {
        break;
      }
      
      clusters[clusters.length - 1].push(clusters[0]);
      clusters.splice(0, 1);
    }
  }
  
  for (let i = 0; i < k; i++) {
    colors.push(color(random(0, 255), random(0, 255), random(0, 255)));
  }
}

function draw() {
  if (frameCount % 20 != 0) {
    return;
  }
  
  background(color('#181818'));
  
  stroke(0);
  strokeWeight(2);
  
  centroids = [];
  for (let i = 0; i < k; i++) {
    centroids.push(getCentroid(i));
  }
  
  for (let i = 0; i < k; i++) {
    let cluster = clusters[i];
    
    for (let j of cluster) {
      let p = points[j];
      let c = colors[i];
      
      fill(c);
      circle(p.x, p.y, 20);
    }
  }
  
  for (let i = 0; i < k; i++) {
    let p = centroids[i];
    let c = colors[i];
    
    stroke(255);
    fill(c);
    circle(p.x, p.y, 30);
  }
  
  let newClusters = [];
  for (let i = 0; i < k; i++) {
    newClusters.push([]);
  }
  
  for (let i = 0; i < n; i++) {
    let p = points[i];
    let d = 9999999999;
    let newK = -1;
    
    for (let j = 0; j < k; j++) {
      let c = centroids[j];
      let dd = p5.Vector.sub(p, c).mag();
      
      if (dd < d) {
        d = dd;
        newK = j;
      }
    }
    
    newClusters[newK].push(i);
  }
  clusters = newClusters;
}

function windowResized() {
  for (let point of points) {
    point.x *= windowWidth / width;
    point.y *= windowHeight / height;
  }
  resizeCanvas(windowWidth, windowHeight);
}

function getCentroid(i) {
  let c = createVector(0, 0);
  for (let j of clusters[i]) {
    c.add(points[j]);
  }
  return c.div(clusters[i].length);
}
