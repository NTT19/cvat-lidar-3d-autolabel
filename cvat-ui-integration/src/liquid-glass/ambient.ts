// Ambient background for the T019 CVAT build: nebula blobs, a starfield and
// the odd shooting star behind the glass.
// SPDX-License-Identifier: MIT
//
// Cost model:
// - Stars are drawn once into two canvases (redrawn only on window resize).
// - All motion is CSS on whole layers: blobs drift (`transform`), star layers
//   twinkle (`opacity`) and sway a few pixels (`transform`), meteors streak
//   (`transform` + `opacity`). The compositor does it; no per-frame JS or paint.
// - Browsers pause CSS animations in hidden tabs on their own.

const STAR_MARGIN_PX = 24; // star layers are this much larger than the viewport so they can sway
const MAX_DPR = 1.5;

// Small deterministic RNG so the sky looks the same after every reload/resize.
function rng(seed: number): () => number {
    let s = seed >>> 0;
    return () => {
        s = (s + 0x6d2b79f5) >>> 0;
        let t = s;
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

function drawStars(canvas: HTMLCanvasElement, density: number, maxRadius: number, seed: number): void {
    const dpr = Math.min(window.devicePixelRatio || 1, MAX_DPR);
    const width = window.innerWidth + STAR_MARGIN_PX * 2;
    const height = window.innerHeight + STAR_MARGIN_PX * 2;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, width, height);

    const random = rng(seed);
    const count = Math.round((width * height) / 10000 * density);
    for (let i = 0; i < count; i++) {
        const x = random() * width;
        const y = random() * height;
        const r = 0.35 + random() ** 3 * maxRadius;
        const alpha = 0.35 + random() * 0.65;
        // Mostly white, some cool blue and warm stars.
        const hue = random();
        const color = hue < 0.15 ? '255, 220, 190' : hue < 0.4 ? '190, 210, 255' : '255, 255, 255';
        ctx.fillStyle = `rgba(${color}, ${alpha.toFixed(2)})`;
        ctx.beginPath();
        ctx.arc(x, y, r, 0, Math.PI * 2);
        ctx.fill();
        if (r > maxRadius * 0.6) {
            // A soft halo on the brightest stars.
            const glow = ctx.createRadialGradient(x, y, 0, x, y, r * 5);
            glow.addColorStop(0, `rgba(${color}, ${(alpha * 0.35).toFixed(2)})`);
            glow.addColorStop(1, `rgba(${color}, 0)`);
            ctx.fillStyle = glow;
            ctx.fillRect(x - r * 5, y - r * 5, r * 10, r * 10);
        }
    }
}

function placeMeteor(meteor: HTMLElement): void {
    meteor.style.left = `${10 + Math.random() * 70}%`;
    meteor.style.top = `${Math.random() * 45}%`;
}

export function mountAmbient(): void {
    if (document.querySelector('.lg-ambient')) return;

    const layer = document.createElement('div');
    layer.className = 'lg-ambient';
    layer.setAttribute('aria-hidden', 'true');

    // Nebula / colour blobs.
    for (let i = 0; i < 4; i++) {
        layer.appendChild(document.createElement('i'));
    }

    document.body.prepend(layer);

    // The space sky only belongs to the dark mode.
    if (document.documentElement.dataset.lgMode === 'light') return;

    // Two star layers: many faint far stars, fewer bright near ones.
    const far = document.createElement('canvas');
    far.className = 'lg-stars lg-stars-far';
    const near = document.createElement('canvas');
    near.className = 'lg-stars lg-stars-near';
    layer.append(far, near);

    // Shooting stars: re-positioned at the start of each pass.
    for (let i = 0; i < 2; i++) {
        const meteor = document.createElement('s');
        meteor.className = 'lg-meteor';
        placeMeteor(meteor);
        meteor.addEventListener('animationiteration', () => placeMeteor(meteor));
        layer.appendChild(meteor);
    }

    const paint = (): void => {
        drawStars(far, 2.2, 0.9, 7);
        drawStars(near, 0.35, 1.6, 42);
    };
    paint();

    let resizeTimer = 0;
    window.addEventListener('resize', () => {
        window.clearTimeout(resizeTimer);
        resizeTimer = window.setTimeout(paint, 250);
    }, { passive: true });
}
