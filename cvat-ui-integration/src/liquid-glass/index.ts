// Liquid Glass theme switch for the T019 CVAT build.
// SPDX-License-Identifier: MIT
//
// URL options (each is remembered in this browser):
//   ?glass=off | on              turn the whole theme off / on
//   ?mode=dark | light           dark space look (default) or light glass
//   ?tone=aurora | ocean | sunset  accent colour family (default aurora)
//   ?bg=static | live            stop / resume the drifting background

import './liquid-glass.scss';
import { mountAmbient } from './ambient';
import { enablePointerFx } from './pointer-fx';
import { enableSegmented } from './segmented';

const TONES = ['aurora', 'ocean', 'sunset'];

function readOption(param: string, storageKey: string, allowed: string[], fallback: string): string {
    try {
        const fromUrl = new URLSearchParams(window.location.search).get(param);
        if (fromUrl && allowed.includes(fromUrl)) {
            window.localStorage.setItem(storageKey, fromUrl);
        }
        const stored = window.localStorage.getItem(storageKey);
        return stored && allowed.includes(stored) ? stored : fallback;
    } catch (_error) {
        return fallback;
    }
}

const root = document.documentElement;
const glassEnabled = readOption('glass', 'cvat.liquidGlass', ['on', 'off'], 'on') === 'on';
root.classList.toggle('cvat-lg', glassEnabled);

if (glassEnabled) {
    root.dataset.lgMode = readOption('mode', 'cvat.liquidGlass.mode', ['dark', 'light'], 'dark');
    root.dataset.lgTone = readOption('tone', 'cvat.liquidGlass.tone', TONES, 'aurora');
    root.dataset.lgBg = readOption('bg', 'cvat.liquidGlass.bg', ['live', 'static'], 'live');
    if (document.body) {
        mountAmbient();
    } else {
        document.addEventListener('DOMContentLoaded', mountAmbient, { once: true });
    }
    enablePointerFx();
    enableSegmented();
}
