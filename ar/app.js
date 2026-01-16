// Minimal TF.js webcam inference + simple Grad-CAM overlay
const video = document.getElementById('cam');
const canvas = document.getElementById('overlay');
const ctx = canvas.getContext('2d');
const statusEl = document.getElementById('status');
let model = null;
let modelInputSize = [224,224];

async function setupCamera() {
  const constraints = { video: { facingMode: 'environment' } };
  try {
    const stream = await navigator.mediaDevices.getUserMedia(constraints);
    video.srcObject = stream;
    await new Promise((res)=> video.onloadedmetadata = res);
    resizeCanvas();
  } catch (e) {
    statusEl.textContent = 'Camera access denied';
    console.error(e);
  }
}

function resizeCanvas(){
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
}

function preprocessImage(videoEl){
  return tf.tidy(()=>{
    const tensor = tf.browser.fromPixels(videoEl).toFloat();
    const resized = tf.image.resizeBilinear(tensor, modelInputSize);
    const norm = resized.div(255.0);
    const batched = norm.expandDims(0);
    return batched;
  });
}

async function loadModel(){
  try{
    model = await tf.loadLayersModel('models/model.json');
    statusEl.textContent = 'Model loaded';
    // infer input size
    const inputShape = model.inputs[0].shape; // [null,h,w,c]
    if(inputShape && inputShape.length>=4){
      modelInputSize = [inputShape[1] || 224, inputShape[2] || 224];
    }
  }catch(e){
    statusEl.textContent = 'Failed to load model (place converted TF.js model in ar/models/)';
    console.error(e);
  }
}

// Very small Grad-CAM implementation for tfjs LayersModel
async function gradCAM(inputTensor){
  // Find last conv layer
  let lastConv = null;
  for(let i=model.layers.length-1;i>=0;i--){
    if(model.layers[i].getClassName().toLowerCase().includes('conv')){ lastConv = model.layers[i]; break; }
  }
  if(!lastConv){ console.warn('No conv layer found for Grad-CAM'); return null; }

  const convOutModel = tf.model({inputs: model.inputs, outputs: lastConv.output});
  const gradsModel = tf.model({inputs: model.inputs, outputs: model.outputs.concat(convOutModel.outputs)});

  return tf.tidy(()=>{
    const [pred, convOutputs] = tf.tidy(()=>{
      const out = gradsModel.predict(inputTensor);
      // out is [pred, convOut]
      const predTensor = tf.tensor(out[0].dataSync());
      return [out[0], out[1]];
    });
  });
}

function drawHeatmapOnCanvas(heatmap){
  // heatmap: Float32Array or 2D array normalized 0..1 sized small
  const w = canvas.width; const h = canvas.height;
  const img = ctx.getImageData(0,0,w,h);
  for(let y=0;y<h;y++){
    for(let x=0;x<w;x++){
      const i = (y*w + x)*4;
      // sample heatmap at scaled position
      const hx = Math.floor(x / w * heatmap.width);
      const hy = Math.floor(y / h * heatmap.height);
      const v = heatmap.data[hy * heatmap.width + hx];
      // apply red tint
      img.data[i] = Math.min(255, img.data[i] + v*200);
      img.data[i+1] = img.data[i+1] * (1 - v*0.7);
    }
  }
  ctx.putImageData(img,0,0);
}

async function runFrame(){
  if(!model) { requestAnimationFrame(runFrame); return; }
  if(video.readyState < 2){ requestAnimationFrame(runFrame); return; }
  resizeCanvas();
  ctx.clearRect(0,0,canvas.width,canvas.height);

  const input = preprocessImage(video);
  try{
    const pred = await model.predict(input);
    const prob = Array.isArray(pred.dataSync) ? pred.dataSync()[0] : pred.dataSync()[0];
    statusEl.textContent = 'Prob(fracture): ' + prob.toFixed(3);

    // Simple overlay: draw bounding box center if prob>threshold
    if(prob > 0.5){
      ctx.strokeStyle = 'rgba(255,0,0,0.9)'; ctx.lineWidth = 6;
      const bx = canvas.width*0.2; const by = canvas.height*0.2;
      const bw = canvas.width*0.6; const bh = canvas.height*0.6;
      ctx.strokeRect(bx,by,bw,bh);
      ctx.fillStyle = 'rgba(255,0,0,0.2)'; ctx.fillRect(bx,by,bw,bh);
    }

  }catch(e){ console.error('Inference error',e); }
  input.dispose();
  requestAnimationFrame(runFrame);
}

async function main(){
  await setupCamera();
  await loadModel();
  runFrame();
}

main();
