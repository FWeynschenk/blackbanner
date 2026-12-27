# Black Banner

![Qin swordsmen and halberdiers meeting a Zhao line](preview.jpg)

A Qin dynasty battle game for the browser. Command an army of several hundred men from above, and at any moment step into one of them, or into the general, and fight in first or third person.

Play it at https://flwe.nl/blackbanner/.

Three battles: Changping (260 BC, against Zhao), the Chu crossing (223 BC) and North of the wall (215 BC, against the Xiongnu). Alone, or online with up to eight players.

## Run it

It is a static site with no build step, but it needs a web server because it loads its own files:

    npm start        # npx serve . --listen 8080

Then open http://localhost:8080. It needs a desktop browser with WebGL 2, a keyboard and a mouse. Graphics settings are Low, Medium, High and Ultra, and the resolution adapts to the frame rate.

## Play

| Commanding | |
| --- | --- |
| Click, drag, 1 to 9, 0 | Select units, select all |
| Right click, right drag | March or attack, march and face |
| H X Z B N K | Hold, charge, follow me, formation, fire at will, captains decide |
| Tab or double click a man | Become a soldier |
| Space | Slow time |

| Fighting | |
| --- | --- |
| Hold and release left mouse | Attack; move the mouse left, right, up or down to choose the blow |
| Right mouse | Block |
| W A S D, Shift | Move, run or gallop |
| Q, F, V | Change weapon, mount or dismount, first or third person |
| T | Become the man you look at |
| G, then the order keys | Order the selected units while you fight |
| R | Rally the men around the general |
| Tab | Rise above the field |

If you die, press E to take the nearest man's place.

## Play online

Choose Play online, host a battle, and send the room code or the invite link. Up to eight people fight against each other or together against the computer. The units of a side are shared among the players on it, and the computer leads a side with nobody on it. People can join while the battle is going on.

There is no game server. The host's browser runs the battle and the others connect to it directly over WebRTC, so players can see each other's internet address. If the host leaves, the next player carries the battle on. Public Nostr relays are used only to find each other; the list is in `src/net.js`. Some strict company or mobile networks block direct connections.

For testing without a network, add `?local` to the address and open the game in two tabs.

## Code

| File | What it does |
| --- | --- |
| `src/sim.js`, `ai.js`, `data.js` | Battle at 60 steps a second: formations, blade sweeps against body capsules, bolts with gravity and drag, trampling, morale; captains and enemy commander; units, weapons, battles |
| `src/phys.js` | Ragdolls for the fallen (Rapier) |
| `src/pose.js`, `army.js`, `draw.js` | Animation, inverse kinematics, instanced skinned soldiers with levels of detail |
| `src/gfx.js`, `shade.js`, `world.js`, `terrain.js`, `fx.js` | Renderer, shaders, landscape, grass, water, particles |
| `src/player.js`, `main.js`, `audio.js` | Possession, cameras, input, orders, interface, sound |
| `src/net.js`, `online.js`, `wire.js`, `pilot.js` | Rooms, lobby and hosting, snapshots with prediction and smoothing, one set of controls for near and far players |
| `tools/online.mjs`, `net.mjs` | Several players in one battle: without a browser (with delay and packet loss), and with real pages |
| `tools/battle.mjs`, `duel.mjs` | Balance checks without graphics |
| `tools/play.mjs`, `shot.mjs`, `view.html` | Scripted play and a model viewer |
| `tools/assets/` | Scripts that built `assets/` from the sources below |

## Publishing

Live at https://flwe.nl/blackbanner/. Every push to `main` publishes it (`.github/workflows/publish.yml`), without `tools/`, `README.md`, `package.json`, `view.html` and `src/view.js`.

## Credits

The code is MIT licensed (`LICENSE`). The assets and libraries below keep their own licences.

- Horse: "HORSE [DRAFT HORSE]" by BlueMesh, CC BY 4.0, https://sketchfab.com/3d-models/725065392aad4b04b7a172f8cd965497. Changed: rig simplified, coat made tintable, new mane, tail and tack. Keep this credit wherever you use the game.
- People: MakeHuman, CC0. Motion: Quaternius Universal Animation Library, CC0. Ground, rocks, plants and skies: Poly Haven, CC0.
- Sounds: OpenGameArt contributors StarNinjas, artisticdude, HaelDB, TinyWorlds, Some Weirdo, EZduzziteh and Vehicle; the rest are synthesised.
- Lettering: Yuji Boku, SIL Open Font License. Code libraries: three.js (MIT), Rapier (Apache 2.0) and Trystero (MIT), licences in `vendor/`.
