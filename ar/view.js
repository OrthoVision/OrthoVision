// Simple three.js viewer that loads a 3D model based on a query param 'model'
const container = document.getElementById('viewer');
const imgEl = document.getElementById('sourceImg');

function getQuery(name){
  const params = new URLSearchParams(window.location.search);
  return params.get(name);
}

const modelName = getQuery('model');
const imgSrc = getQuery('img');
if(imgSrc){
  try{ imgEl.src = decodeURIComponent(imgSrc); }catch(e){ imgEl.src = imgSrc; }
}

// default model path mapping — user should export or provide glb models under ar/models_3d/
const modelPath = modelName ? `models_3d/${modelName}.glb` : `models_3d/bone_default.glb`;

// three.js scene
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 1000);
const renderer = new THREE.WebGLRenderer({ alpha:true, antialias:true });
renderer.setSize(540,720);
container.appendChild(renderer.domElement);

camera.position.set(0,1.5,3);
const light = new THREE.DirectionalLight(0xffffff,1);
light.position.set(5,10,7.5);
scene.add(light);
const amb = new THREE.AmbientLight(0xffffff,0.5);
scene.add(amb);

const loader = new THREE.GLTFLoader();
loader.load(modelPath, (g)=>{
  const model = g.scene;
  model.rotation.x = -Math.PI/2;
  model.scale.set(1.2,1.2,1.2);
  scene.add(model);
}, undefined, (e)=>{ console.error('3D load error',e); });

function animate(){
  requestAnimationFrame(animate);
  renderer.render(scene,camera);
}
animate();
