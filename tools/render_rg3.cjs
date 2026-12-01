'use strict';

// Original inspection renderer, with two additional v6 defect profiles.
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const { createHash } = require('node:crypto');

const W = 1280;
const H = 1024;
const CN_FACE = {
  top: [[72,-25],[108,-18],[157,-14],[245,-12],[422,-10],[625,-9],[815,-8],[963,-7],[992,-7],[1006,-5]],
  bottom: [[72,9],[108,13],[157,14],[245,13],[422,12],[625,11],[815,10],[963,9],[992,5],[1006,-5]],
  faceGradient: ['#101216','#393a3e','#191c1f','#0d0f12','#26282b'],
};
const RG_FACE = {
  top: [[155,2],[190,-2],[230,-9],[290,-26],[370,-51],[455,-87],[550,-132],[646,-179],[740,-229],[840,-284],[925,-331],[980,-365],[1001,-378]],
  bottom: [[155,52],[190,41],[230,29],[290,9],[370,-18],[455,-55],[550,-101],[646,-150],[740,-203],[840,-261],[925,-309],[980,-351],[1001,-378]],
  faceGradient: ['#17181a','#464748','#252729','#101214','#323436'],
};

// Full-sized shoulder outlines are distinct from the thin flexible rail. CN7 has
// a compact upright return. RG3 has a contoured, wide fastening foot.
const FEET = {
  CN7: {
    head: 'M0 -121 Q7 -130 19 -129 L42 -124 Q51 -121 50 -115 L43 -110 L35 -109 L35 -64 C35 -44 46 -33 72 -25',
    back: 'C44 5 20 -10 16 -28 Q12 -38 12 -58 L12 -111 L2 -115 Q-2 -116 0 -121 Z',
  },
  RG3: {
    head: 'M0 17 L9 1 Q33 -11 50 -12 Q71 -18 90 -10 Q110 -2 123 3 Q139 8 155 2',
    back: 'C127 58 112 62 92 59 Q63 59 45 50 L17 48 Q6 45 8 36 L0 29 Z',
  },
};

function randomFor(id) {
  let state = createHash('sha256').update('real-profile-inspection-v1:' + id).digest().readUInt32LE(0);
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), state | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const f = (number) => number.toFixed(2);
const p = ([x,y]) => f(x) + ' ' + f(y);

function line(points, initial = 'M') {
  return initial + points.map(p).join(' L');
}

function interpolate(points, x) {
  const i = points.findIndex((point) => x <= point[0]);
  if (i <= 0) return i === 0 ? points[0][1] : points.at(-1)[1];
  const [x0, y0] = points[i - 1];
  const [x1, y1] = points[i];
  const a = points[Math.max(0, i - 2)];
  const b = points[Math.min(points.length - 1, i + 1)];
  const slope0 = (y1 - a[1]) / (x1 - a[0]);
  const slope1 = (b[1] - y0) / (b[0] - x0);
  const dx = x1 - x0;
  const t = (x - x0) / dx;
  const t2 = t * t;
  const t3 = t2 * t;
  return (2 * t3 - 3 * t2 + 1) * y0 + (t3 - 2 * t2 + t) * dx * slope0 +
    (-2 * t3 + 3 * t2) * y1 + (t3 - t2) * dx * slope1;
}

function track(from, to, getY, step = 13) {
  const n = Math.max(1, Math.ceil(Math.abs(to - from) / step));
  return Array.from({ length: n + 1 }, (_, i) => {
    const x = from + (to - from) * i / n;
    return [x, getY(x)];
  });
}

function gray(v, warmth) {
  return 'rgb(' + [v + warmth, v, v - warmth].map(Math.round).join(',') + ')';
}

function faceFeature(x0, x1, lo, hi, section, style) {
  const edgeA = track(x0, x1, (x) => section(x, lo));
  const edgeB = track(x1, x0, (x) => section(x, hi));
  return '<path d="' + line(edgeA) + line(edgeB, ' L') + ' Z" ' + style + '/>';
}

function railStroke(x0, x1, depth, section, color, width, opacity) {
  const points = track(x0, x1, (x) => section(x, depth));
  return '<path d="' + line(points) + '" fill="none" stroke="' + color + '" stroke-width="' +
    width + '" opacity="' + opacity + '" stroke-linecap="round"/>';
}

function gasSplay(rng, from, to, section) {
  const length = 135 + 85 * rng();
  const start = from + 90 + rng() * (to - from - length - 190);
  let marks = '';
  for (let i = 0; i < 31; i++) {
    const y0 = .20 + rng() * .58;
    const shift = (.48 - y0) * (.15 + rng() * .36);
    const x0 = start + rng() * length * .59;
    const span = 12 + rng() * length * .44;
    const opaque = .34 + .49 * rng();
    const width = .48 + 1.32 * rng();
    const wave = (x) => {
      const t = (x - x0) / span;
      return section(x, y0 + Math.sin(t * Math.PI) * shift + .027 * Math.sin(i + 6 * t));
    };
    const points = track(x0, x0 + span, wave, 7);
    marks += '<path d="' + line(points) + '" fill="none" stroke="url(#silver)" stroke-width="' +
      f(width) + '" opacity="' + f(opaque) + '" stroke-linecap="round"/>';
  }
  return marks;
}

function clips(family, underside, from, to, section) {
  if (!underside) return '';
  const positions = family === 'CN7' ? [222,403,612,832,950] : [237,327,448,567,684,826,936];
  let result = '';
  for (const x of positions) {
    if (x < from + 36 || x > to - 25) continue;
    const y = section(x,.62);
    const angle = Math.atan2(section(x+9,.62) - section(x-9,.62),18) * 180 / Math.PI;
    const factor = Math.max(.63, Math.min(1.13, (section(x,1)-section(x,0))/27));
    result += '<g transform="translate(' + p([x,y]) + ') rotate(' + f(angle) + ') scale(' + f(factor) + ')">' +
      '<path d="M-10 -2 Q-8 -5 -4 -5 H8 Q11 -4 11 0 L10 7 Q8 11 4 11 H-7 Q-11 8 -11 3Z" fill="#212325" stroke="#131517" stroke-width=".8"/>' +
      '<path d="M-7 -2 H8 M-8 1 V6 Q-8 8 -5 8 H6" fill="none" stroke="#64676a" opacity=".52" stroke-width=".8"/>' +
      '<path d="M-3 0 H4 Q5 0 5 1 V4 H-3 Q-4 3 -3 0Z" fill="#0c0d0e"/></g>';
  }
  return result;
}

function renderSvg(record, forcedNormal = false) {
  const name = record.PART_NAME || '';
  const family = /^CN7\b/.test(name) ? 'CN7' : /^RG3\b/.test(name) ? 'RG3' : null;
  if (!family) throw new Error('No reference geometry for ' + name);
  const left = /\bLH\s*$/.test(name);
  const geometry = family === 'CN7' ? CN_FACE : RG_FACE;
  const foot = FEET[family];
  const label = forcedNormal ? 'none' : record.synthetic_pattern;
  const rng = randomFor(record._id);
  const r = Array.from({length: 16}, () => rng());
  const underside = r[0] < (family === 'RG3' ? .32 : .15);
  const scale = .86 + .18 * r[1];
  const angle = family === 'CN7' ? -8 + 20 * r[2] : -11 + 22 * r[2];
  const rotation = left ? -angle : angle;
  const tilt = .81 + .29 * r[3];
  const xPos = 635 + 43 * (r[4] - .5);
  const yPos = (family === 'CN7' ? 537 : 653) + 65 * (r[5] - .5);
  const ambient = 235 + 11 * r[6];
  const warmth = -3 + 6 * r[7];
  const shadowOpacity = .10 + .10 * r[8];
  const sheen = .34 + .43 * r[9];
  const short = label === 'short_shot';
  const bent = label === 'shrinkage_warp' || (label === 'unspecified' && record.PassOrFail === 'N');
  const from = geometry.top[0][0];
  const full = geometry.top.at(-1)[0];
  const to = full - (short ? 108 + 101 * r[10] : 0);
  const bow = (x) => {
    if (!bent) return 0;
    const ramp = Math.max(0, (x - 405) / (full - 405));
    return (r[11] < .70 ? 1 : -1) * (55 + 42 * r[12]) * Math.sin(ramp * Math.PI * .55) ** 1.30;
  };
  const section = (x, depth) => {
    const top = interpolate(geometry.top, x);
    const bottom = interpolate(geometry.bottom, x);
    return top + depth * (bottom - top) + bow(x);
  };
  // A flash is a thin sheet of excess resin, attached to a local parting edge.
  // Keep the original strip surface in place while extending a segment of its outline.
  const flashStart = from + 30 + r[10] * 390;
  const flashSpan = 105 + r[11] * 105;
  const flashHeight = 5 + r[12] * 10;
  function flange(x) {
    const u = (x - flashStart) / flashSpan;
    if (u <= 0 || u >= 1) return 0;
    const irregular = .76 + .16 * Math.sin(19*u+r[13]) + .08*Math.cos(41*u+r[14]);
    return flashHeight * Math.pow(Math.sin(Math.PI*u), .6) * irregular;
  }
  const flash = label === 'flash';
  const top = track(from,to,(x) => section(x,0) - (flash ? flange(x) : 0),flash ? 3 : 13).slice(1);
  const bottom = track(to,from,(x) => section(x,1));
  let tipEdge = '';
  if (short) {
    const tip = (depth) => section(to,depth);
    tipEdge = ' Q' + p([to+4,tip(.10)]) + ' ' + p([to-4,tip(.25)]) + ' Q' +
      p([to-12,tip(.47)]) + ' ' + p([to-6,tip(.63)]) + ' Q' +
      p([to-3,tip(.79)]) + ' ' + p([to-11,tip(.88)]) + ' Q' +
      p([to-13,tip(.95)]) + ' ' + p([to-9,tip(1)]);
  }
  const outline = foot.head + line(top,' L') + tipEdge + line(bottom.slice(short ? 1 : 0),' L') + ' ' + foot.back;
  const paintStart = family === 'CN7' ? from + 25 : from + 4;
  const paintEnd = to - (short ? 8 : 9);
  let surface = '';
  if (family === 'RG3') {
    surface += '<path d="M4 18 Q37 4 61 5 Q88 7 117 17 L145 14 Q123 28 104 39 Q74 46 43 36 L13 36 Z" fill="url(#footlight)" opacity=".87"/>' +
      '<path d="M18 20 Q38 13 56 14 Q80 15 97 26 Q79 36 56 32 L24 31 Z" fill="#17191b" stroke="#4d4f50" stroke-width="1.1" opacity=".89"/>' +
      '<path d="M9 11 Q35 -6 54 -6 Q80 -11 106 5 M33 46 Q69 55 94 53 Q122 51 158 40" fill="none" stroke="#646769" stroke-width="1.4" opacity=".46"/>';
    if (underside) surface += '<path d="M37 25 Q49 19 65 22 L79 27 L72 31 L41 30 Z" fill="#08090a" stroke="#36383a"/>' +
      '<path d="M111 34 L126 28 L138 28 L137 35 L124 41 L111 40 Z" fill="#131416" stroke="#626467" stroke-width="1.1"/>';
  } else {
    surface += '<path d="M6 -120 Q19 -127 41 -119 L45 -116 L38 -113 L16 -113 Z" fill="#4d4f52" opacity=".75"/>' +
      '<path d="M22 -108 L22 -61 Q24 -28 59 -15" fill="none" stroke="#707275" stroke-width="2.5" opacity=".31"/>';
  }
  const facetDiv = underside ? .28 : .22;
  surface += faceFeature(paintStart,paintEnd,.06,facetDiv,section,'fill="#4b4e50" opacity="'+f(sheen*.68)+'"');
  surface += faceFeature(paintStart,paintEnd,facetDiv,.67,section,'fill="url(#facet)" opacity="'+f(.51+.32*r[13])+'"');
  surface += faceFeature(paintStart,paintEnd,.69,.94,section,'fill="#080a0b" opacity=".56"');
  surface += railStroke(paintStart,paintEnd,.07,section,'#939598',.85,f(.33+.31*r[9]));
  surface += railStroke(paintStart+12,paintEnd,.23,section,'#9e9fa1',.68,f(.24+.24*r[9]));
  surface += railStroke(paintStart,paintEnd,.87,section,'#777a7d',1.05,.43);
  surface += clips(family,underside,from,to,section);
  if (flash) {
    const edgeA = track(flashStart,flashStart+flashSpan,(x)=>section(x,0)-flange(x),3);
    const edgeB = track(flashStart+flashSpan,flashStart,(x)=>section(x,0),3);
    surface += '<path d="' + line(edgeA) + line(edgeB,' L') + ' Z" fill="#393b3d"/>' +
      '<path d="' + line(edgeA) + '" fill="none" stroke="#696b6c" stroke-width=".8" opacity=".78"/>';
  }
  if (label === 'gas_mark') surface += gasSplay(rng,paintStart,paintEnd,section);
  if (short) surface += '<path d="M' + p([to-4,section(to,.17)]) + ' Q' +
    p([to-11,section(to,.46)]) + ' ' + p([to-9,section(to,.81)]) +
    '" fill="none" stroke="#797b7a" stroke-width="1.55" opacity=".68"/>';
  const bgStart = gray(ambient+6,warmth);
  const bgEnd = gray(ambient-9,warmth);
  const backdrop = gray(ambient-1,warmth);
  const modelFade = geometry.faceGradient.map((color, i) =>
    '<stop offset="' + [0,.15,.37,.78,1][i] + '" stop-color="' + color + '"/>').join('');
  const pose = 'translate(' + p([xPos,yPos]) + ') rotate(' + f(rotation) + ') scale(' +
    p([left ? -scale : scale,scale*tilt]) + ') translate(-500 0)';
  return '<svg xmlns="http://www.w3.org/2000/svg" width="' + W + '" height="' + H +
    '" viewBox="0 0 1280 1024"><defs>' +
    '<radialGradient id="surface" cx="' + f(.40 + .20*r[14]) + '" cy="' + f(.39+.21*r[15]) +
    '" r=".79"><stop stop-color="' + bgStart + '"/><stop offset=".65" stop-color="' + backdrop +
    '"/><stop offset="1" stop-color="' + bgEnd + '"/></radialGradient>' +
    '<linearGradient id="bodygrey" x1="0" x2=".25" y1="0" y2="1">' + modelFade + '</linearGradient>' +
    '<linearGradient id="facet" x1="0" y1="0" x2="1" y2=".41"><stop stop-color="#292c2f"/><stop offset=".36" stop-color="#434548"/><stop offset=".70" stop-color="#17191b"/><stop offset="1" stop-color="#444548"/></linearGradient>' +
    '<linearGradient id="footlight" x1="0" y1="0" x2=".44" y2="1"><stop stop-color="#4f5051"/><stop offset=".37" stop-color="#2b2d2e"/><stop offset="1" stop-color="#151719"/></linearGradient>' +
    '<linearGradient id="silver"><stop stop-color="#a4aaab" stop-opacity=".55"/><stop offset=".34" stop-color="#e1e2dc"/><stop offset=".8" stop-color="#bfc3c0"/><stop offset="1" stop-color="#d0d2cf" stop-opacity=".16"/></linearGradient>' +
    '<clipPath id="ribbon"><path d="' + outline + '"/></clipPath>' +
    '<filter id="penumbra" x="-4%" y="-16%" width="108%" height="133%"><feGaussianBlur stdDeviation="4.2"/></filter>' +
    '</defs><rect width="1280" height="1024" fill="url(#surface)"/>' +
    '<g transform="' + pose + '">' +
    '<path d="' + outline + '" transform="translate(3 9)" fill="#303336" opacity="' + f(shadowOpacity) + '" filter="url(#penumbra)" stroke="#4c4d4f" stroke-width="7"/>' +
    '<path d="' + outline + '" fill="url(#bodygrey)" stroke="#111416" stroke-width="1.20"/>' +
    '<g clip-path="url(#ribbon)">' + surface + '</g></g></svg>';
}


// The Python entry point validates the CSV and gives this worker only missing product IDs.
async function main() {
  const output = process.argv[2];
  if (!output) throw new Error('Usage: python v6_images.py --csv <v6.csv> --root <image collection>');
  const fallbackModules = path.join(os.homedir(),'.cache','codex-runtimes','codex-primary-runtime','dependencies','node','node_modules');
  const modulePaths = [__dirname,process.cwd(),process.env.CODEX_NODE_MODULES,fallbackModules].filter(Boolean);
  const sharp = require(require.resolve('sharp',{paths:modulePaths}));
  sharp.cache(false);
  sharp.concurrency(1);
  const chunks = [];
  for await (const chunk of process.stdin) chunks.push(chunk);
  const tasks = JSON.parse(Buffer.concat(chunks).toString('utf8'));
  const patterns = new Set(['none','short_shot','gas_mark','shrinkage_warp','flash']);
  async function renderBatch() {
    for (const item of tasksIterator) {
      if (!/^[a-f0-9]{24}$/.test(item._id) || !patterns.has(item.synthetic_pattern))
        throw new Error('Invalid inspection record: '+item._id);
      const svg = renderSvg(item);
      const jpeg = await sharp(Buffer.from(svg)).jpeg({quality:91,chromaSubsampling:'4:4:4'}).toBuffer();
      await fs.writeFile(path.join(output,item._id+'.jpg'),jpeg,{flag:'wx'});
    }
  }
  const tasksIterator = tasks.values();
  await Promise.all(Array.from({length:4},renderBatch));
}
if (require.main === module) main().catch(error => { console.error(error); process.exitCode=1; });
