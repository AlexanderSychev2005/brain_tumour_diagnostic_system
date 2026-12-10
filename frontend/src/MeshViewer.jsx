import { useEffect, useRef } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { VRButton } from 'three/examples/jsm/webxr/VRButton.js';

// Mesh vertices are in millimetres, centred on the brain: x = patient left, y = superior, z = anterior.
const LAYERS = {
  brain: { color: 0x9aa4b2, opacity: 0.12, order: 0 },
  wt: { color: 0x22c55e, opacity: 0.35, order: 1 },
  tc: { color: 0xef4444, opacity: 0.6, order: 2 },
  et: { color: 0x3b82f6, opacity: 0.95, order: 3 },
};
const VR_SCALE = 0.003; // 1 mm -> 3 mm in the headset: a head of about 55 cm, 0.9 m away it fills roughly a third of the view
const VR_POSITION = [0, 1.5, -0.9]; // a little below the eyes of a standing person (1.6 m)

const decode = (b64, Type) => {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Type(bytes.buffer);
};

// uncertainty 0..255 -> dark blue, red, yellow
const heat = (u) => {
  const t = u / 255;
  return [Math.min(1, 0.3 + 1.4 * t), Math.max(0, 1.6 * t - 0.3), Math.max(0, 0.6 - 1.2 * t)];
};

function buildMesh(key, mesh) {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(decode(mesh.vertices, Float32Array), 3));
  geometry.setIndex(new THREE.BufferAttribute(decode(mesh.faces, Uint32Array), 1));
  geometry.computeVertexNormals();
  const hasU = Boolean(mesh.u);
  if (hasU) {
    const u = decode(mesh.u, Uint8Array);
    const colors = new Float32Array(u.length * 3);
    u.forEach((value, i) => colors.set(heat(value), i * 3));
    geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  }
  const { color, opacity, order } = LAYERS[key];
  const material = new THREE.MeshStandardMaterial({
    color, transparent: true, opacity, side: THREE.DoubleSide, depthWrite: key === 'et',
    roughness: 0.6, metalness: 0,
  });
  const obj = new THREE.Mesh(geometry, material);
  obj.renderOrder = order;
  obj.userData = { key, hasU };
  return obj;
}

export default function MeshViewer({ meshes, visible, byUncertainty }) {
  const mount = useRef(null);
  const objects = useRef([]);

  useEffect(() => {
    const el = mount.current;
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(window.devicePixelRatio);
    renderer.xr.enabled = true;
    el.appendChild(renderer.domElement);
    el.appendChild(VRButton.createButton(renderer));

    const scene = new THREE.Scene();
    scene.add(new THREE.HemisphereLight(0xffffff, 0x334155, 1.6));
    const sun = new THREE.DirectionalLight(0xffffff, 1.5);
    sun.position.set(100, 200, 300);
    scene.add(sun);

    const group = new THREE.Group();
    scene.add(group);
    objects.current = Object.entries(meshes)
      .filter(([, mesh]) => mesh)
      .map(([key, mesh]) => buildMesh(key, mesh));
    objects.current.forEach((obj) => group.add(obj));

    const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 3000);
    camera.position.set(0, 40, 330);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;

    renderer.xr.addEventListener('sessionstart', () => {
      group.scale.setScalar(VR_SCALE);
      group.position.set(...VR_POSITION);
    });
    renderer.xr.addEventListener('sessionend', () => {
      group.scale.setScalar(1);
      group.position.set(0, 0, 0);
    });

    const resize = () => {
      const { clientWidth: w, clientHeight: h } = el;
      renderer.setSize(w, h);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    };
    const observer = new ResizeObserver(resize);
    observer.observe(el);
    resize();
    renderer.setAnimationLoop(() => {
      controls.update();
      renderer.render(scene, camera);
    });

    return () => {
      renderer.setAnimationLoop(null);
      observer.disconnect();
      controls.dispose();
      objects.current.forEach((obj) => {
        obj.geometry.dispose();
        obj.material.dispose();
      });
      renderer.dispose();
      el.replaceChildren();
    };
  }, [meshes]);

  useEffect(() => {
    objects.current.forEach((obj) => {
      const { key, hasU } = obj.userData;
      const colored = byUncertainty && hasU;
      obj.visible = visible[key];
      obj.material.vertexColors = colored;
      obj.material.color.set(colored ? 0xffffff : LAYERS[key].color);
      obj.material.opacity = colored ? Math.max(LAYERS[key].opacity, 0.85) : LAYERS[key].opacity;
      obj.material.needsUpdate = true;
    });
  }, [meshes, visible, byUncertainty]);

  return <div ref={mount} style={{ width: '100%', height: '100%', position: 'absolute', inset: 0 }} />;
}
