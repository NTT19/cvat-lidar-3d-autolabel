// antd theme that matches the Liquid Glass tone and mode.
// SPDX-License-Identifier: MIT
//
// antd computes its colour palette in JS, so the accent has to be a real colour
// here (not a CSS variable). Keep these in sync with the tone blocks in
// liquid-glass.scss.

import theme from 'antd/lib/theme';
import type { ThemeConfig } from 'antd';

const ACCENTS: Record<string, string> = {
    aurora: '#6a4cff',
    ocean: '#087f8b',
    sunset: '#d23c4c',
};

export function getAntdTheme(): ThemeConfig | undefined {
    const root = document.documentElement;
    if (!root.classList.contains('cvat-lg')) return undefined;

    const accent = ACCENTS[root.dataset.lgTone ?? ''] ?? ACCENTS.aurora;
    const dark = root.dataset.lgMode !== 'light';

    if (!dark) {
        return {
            algorithm: theme.defaultAlgorithm,
            token: {
                colorPrimary: accent,
                colorInfo: accent,
                colorBgLayout: 'transparent',
                borderRadius: 10,
            },
        };
    }

    return {
        algorithm: theme.darkAlgorithm,
        token: {
            colorPrimary: accent,
            colorInfo: accent,
            colorBgLayout: 'transparent',
            // Glass: containers let the card behind them show through.
            colorBgContainer: 'rgba(255, 255, 255, 0.05)',
            colorBgElevated: '#1b1e36',
            colorBorder: 'rgba(255, 255, 255, 0.14)',
            colorBorderSecondary: 'rgba(255, 255, 255, 0.08)',
            colorText: 'rgba(236, 239, 255, 0.92)',
            colorTextSecondary: 'rgba(236, 239, 255, 0.62)',
            borderRadius: 10,
        },
    };
}
