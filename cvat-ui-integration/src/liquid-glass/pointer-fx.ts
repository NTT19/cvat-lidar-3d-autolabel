// Liquid Glass "droplet" hover for the T019 CVAT build.
// SPDX-License-Identifier: MIT
//
// One passive pointermove listener on the document, throttled to one update per
// animation frame. It only touches the single element under the pointer, and only
// sets CSS variables that drive `translate`, `scale` and a highlight position.
// Everything else (spring, glow, press) is CSS, so the browser composites it on
// the GPU without layout.

export const FX_SELECTOR = [
    '.ant-btn.cvat-header-button',
    '.cvat-annotation-header-button',
    '.cvat-canvas-controls-sidebar .anticon',
    '.ant-btn.cvat-canvas3d-perspective-directions-icon',
    '.cvat-canvas3d-perspective-arrow-directions .ant-btn',
    '.cvat-objects-sidebar-tabs .ant-tabs-tab',
    '.cvat-objects-sidebar .ant-radio-button-wrapper',
    '.cvat-appearance-point-reset-btn',
    '.cvat-grid-layout-common-setups .anticon',
    '.ant-btn-primary',
].join(', ');

// How far the droplet leans towards the pointer, and how much it swells.
const MAX_SHIFT_PX = 3;
const HOVER_SCALE = 1.06;
const STRETCH = 0.05;

let current: HTMLElement | null = null;
let pending: PointerEvent | null = null;
let frame = 0;

function reset(el: HTMLElement): void {
    el.style.removeProperty('--lg-tx');
    el.style.removeProperty('--lg-ty');
    el.style.removeProperty('--lg-sx');
    el.style.removeProperty('--lg-sy');
    el.classList.remove('lg-fx-hover');
}

function update(): void {
    frame = 0;
    const event = pending;
    pending = null;
    if (!event) return;

    const target = event.target instanceof Element ? event.target.closest<HTMLElement>(FX_SELECTOR) : null;
    if (target !== current) {
        if (current) reset(current);
        current = target;
        if (current) current.classList.add('lg-fx', 'lg-fx-hover');
    }
    if (!current) return;

    const rect = current.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return;
    // -1..1 from the centre of the element.
    const nx = Math.max(-1, Math.min(1, ((event.clientX - rect.left) / rect.width) * 2 - 1));
    const ny = Math.max(-1, Math.min(1, ((event.clientY - rect.top) / rect.height) * 2 - 1));

    const { style } = current;
    style.setProperty('--lg-x', `${((nx + 1) / 2) * 100}%`);
    style.setProperty('--lg-y', `${((ny + 1) / 2) * 100}%`);
    style.setProperty('--lg-tx', `${(nx * MAX_SHIFT_PX).toFixed(2)}px`);
    style.setProperty('--lg-ty', `${(ny * MAX_SHIFT_PX).toFixed(2)}px`);
    // Stretch along the axis the pointer is pulling, like a drop of water.
    style.setProperty('--lg-sx', (HOVER_SCALE + Math.abs(nx) * STRETCH - Math.abs(ny) * STRETCH * 0.5).toFixed(3));
    style.setProperty('--lg-sy', (HOVER_SCALE + Math.abs(ny) * STRETCH - Math.abs(nx) * STRETCH * 0.5).toFixed(3));
}

function onPointerMove(event: PointerEvent): void {
    // Ignore drags (e.g. rotating the 3D view) and touch: nothing to hover there.
    if (event.buttons !== 0 || event.pointerType === 'touch') return;
    pending = event;
    if (!frame) frame = window.requestAnimationFrame(update);
}

function onPointerLeaveWindow(): void {
    if (current) reset(current);
    current = null;
}

export function enablePointerFx(): void {
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    if (!window.matchMedia('(hover: hover)').matches) return;
    document.addEventListener('pointermove', onPointerMove, { passive: true });
    document.documentElement.addEventListener('pointerleave', onPointerLeaveWindow, { passive: true });
}
