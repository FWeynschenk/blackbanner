// Developer viewer: node tools/shot.mjs drives it.
import * as THREE from 'three'
import { createGfx } from './gfx.js'
import { createArmy, gunzip, loadImage } from './army.js'
import { createWorld } from './world.js'
import { makeTerrain } from './terrain.js'
import { initPose, poseSoldier, poseHorse, writeRow, writeHorse, ROW } from './pose.js'
import { dress, TYPES, WEAPONS, SIDES, COATS } from './data.js'
import { SEAT } from './pose.js'
const q = new URLSearchParams(location.search), $ = k => parseFloat(q.get(k)), log = s => { document.title = s }
window.go = async cfg => {
  const canvas = document.querySelector('canvas'), gfx = createGfx(canvas, cfg.q || 'high'), T = makeTerrain(cfg.map || 'valley')
  const kit = await (await fetch('assets/kit.json')).json(), [kb, anim, ab] = await Promise.all([gunzip('assets/kit_bin.json'), fetch('assets/anim.json').then(r => r.json()), gunzip('assets/anim_bin.json')])
  const imgs = await Promise.all(kit.layers.map(l => Promise.all(['c', 'n', 'm'].map(s => loadImage(`assets/tex/${l}_${s}.webp`))))); initPose(kit, anim, ab)
  const army = createArmy(gfx, kit, kb, imgs, 1200), W = cfg.noworld ? null : await createWorld(gfx, T, imgs[8][0], [imgs[7][0], imgs[7][1]]); if (W) await W.setLight(cfg.sky || 'day')
  let row = 0
  const base = { cls: 'sword', carry: 0, actK: 0, actT: 0, dir: 0, speed: 0, phase: 0, t: 0, seed: .3, legYaw: 0, crouch: 0, air: 0, mounted: 0, aimT: 0, drawT: 0, loadT: 0 }
  const man = (type, side, x, z, yaw, st = {}, lod = 0, wear = [0, 0]) => { const T_ = TYPES[type], w = st.w || T_.main, s = { ...base, seed: Math.sin(x * 12.3 + z * 7.7) * .5 + .5, cls: WEAPONS[w].cls, hasShield: !!T_.shield, ...st }, r = row++; let y = T.height(x, z)
    if (s.mounted) { const h = { speed: s.hs || 0, phase: s.hp || 0, t: 1, seed: s.seed, ...(s.h || {}) }, hr = row++; poseHorse(h); writeHorse(army.bones, hr * ROW); const c = COATS[(s.seed * 7) | 0], hl = lod; for (const [p, t] of [['horse', c], ['mane', c.map(v => v * .5)], ['tack', SIDES[side].cord]]) army.add(p, hl, x, y, z, yaw, hr, s.seed, .1 + wear[0], wear[1] * .5, t); poseSoldier(s); y += SEAT[1] + h.bob; x += Math.sin(yaw) * SEAT[2]; z += Math.cos(yaw) * SEAT[2] } else poseSoldier(s)
    writeRow(army.bones, r * ROW); for (const [p, t] of dress(type, side, s.seed)) army.add(p, lod, x, y, z, yaw, r, s.seed, wear[0], wear[1], t); if (!s.noW) army.add(WEAPONS[w].part, lod, x, y, z, yaw, r, s.seed, wear[0], wear[1], SIDES[side].cord); if (T_.shield) army.add(T_.shield, lod, x, y, z, yaw, r, s.seed, wear[0], wear[1], SIDES[side].paint) }
  const scene = f => { row = 0; army.begin(); f(man); army.end() }, view = (px, py, pz, lx, ly, lz, fov = 50) => { const c = gfx.cam; c.fov = fov; c.updateProjectionMatrix(); c.position.set(px, py > 500 ? py - 1000 : T.height(px, pz) + py, pz); c.lookAt(lx, T.height(lx, lz) + ly, lz); W?.update(.016); for (let i = 0; i < 6; i++) gfx.shadows(px, T.height(px, pz), pz); gfx.render(.016); return gfx.r.info.render.triangles }
  window.V = { man, scene, view, gfx, army, W, T, kit, THREE, poseSoldier, poseHorse, writeRow, writeHorse, ROW }; return true
}
