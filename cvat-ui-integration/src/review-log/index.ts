// Review timing log for the T019 CVAT build.
// SPDX-License-Identifier: MIT
//
// Measures how long an annotator spends on each cuboid and whether they edited it:
// a "visit" starts when a cuboid is selected and ends when another object (or none)
// is selected, the frame changes, or the page is hidden. CVAT also activates an object
// while the pointer hovers it, so visits shorter than MIN_VISIT_MS (hover passes) are
// ignored, and the backend leaves out boxes that only got a glance. Entries are batched and sent to the
// Auto Label backend (`/api/review-log`), which turns them into seconds per cuboid and
// the share of boxes accepted without an edit.
//
// Cost: one Redux subscription that compares a few fields; points are only compared
// when the annotation list itself was replaced (i.e. after an edit).

import { getCVATStore } from 'cvat-store';
import { getAutoLabelDashboardUrl } from 'components/common/auto-label-button';

const MIN_VISIT_MS = 1000;
const FLUSH_EVERY_MS = 30000;
const FLUSH_AT_ENTRIES = 20;

interface Visit {
    jobId: number;
    taskId: number | null;
    frame: number;
    clientID: number;
    serverID: number | null;
    label: string;
    source: string;
    startedAt: number;
    edits: number;
    lastPoints: string;
}

interface ReviewEntry {
    job_id: number;
    task_id: number | null;
    frame: number;
    client_id: number;
    server_id: number | null;
    label: string;
    source: string;
    user: string | null;
    started_at: number;
    duration_ms: number;
    edits: number;
}

let active: Visit | null = null;
let lastStates: unknown = null;
let buffer: ReviewEntry[] = [];
let user: string | null = null;

function endpoint(): string {
    return `${getAutoLabelDashboardUrl()}/api/review-log`;
}

function flush(useBeacon = false): void {
    if (!buffer.length) return;
    const payload = JSON.stringify({ entries: buffer });
    buffer = [];
    try {
        if (useBeacon && navigator.sendBeacon) {
            navigator.sendBeacon(endpoint(), new Blob([payload], { type: 'application/json' }));
            return;
        }
        fetch(endpoint(), {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: payload,
            keepalive: true,
        }).catch(() => undefined);
    } catch (_error) {
        // Logging must never break annotation.
    }
}

function closeVisit(now: number): void {
    if (!active) return;
    const duration = now - active.startedAt;
    if (duration >= MIN_VISIT_MS) {
        buffer.push({
            job_id: active.jobId,
            task_id: active.taskId,
            frame: active.frame,
            client_id: active.clientID,
            server_id: active.serverID,
            label: active.label,
            source: active.source,
            user,
            started_at: active.startedAt,
            duration_ms: Math.round(duration),
            edits: active.edits,
        });
        if (buffer.length >= FLUSH_AT_ENTRIES) flush();
    }
    active = null;
}

function pointsKey(state: any): string {
    return Array.isArray(state?.points) ? state.points.map((v: number) => v.toFixed(3)).join(',') : '';
}

function onStoreChange(): void {
    const root: any = getCVATStore().getState();
    const annotation = root.annotation;
    const job = annotation?.job?.instance;
    const now = performance.timeOrigin + performance.now();
    user = root.auth?.user?.username ?? user;

    if (!job) {
        closeVisit(now);
        return;
    }

    const activatedID: number | null = annotation.annotations.activatedStateID;
    const frame: number = annotation.player.frame.number;
    const states: any[] = annotation.annotations.states;

    if (active && (active.clientID !== activatedID || active.frame !== frame || active.jobId !== job.id)) {
        closeVisit(now);
    }

    if (activatedID !== null && !active) {
        const state = states.find((st) => st.clientID === activatedID);
        if (state && state.shapeType === 'cuboid') {
            active = {
                jobId: job.id,
                taskId: job.taskId ?? null,
                frame,
                clientID: activatedID,
                serverID: state.serverID ?? null,
                label: state.label?.name ?? '',
                source: state.source ?? '',
                startedAt: now,
                edits: 0,
                lastPoints: pointsKey(state),
            };
        }
    } else if (active && states !== lastStates) {
        const state = states.find((st) => st.clientID === active!.clientID);
        const key = pointsKey(state);
        if (state && key !== active.lastPoints) {
            active.edits += 1;
            active.lastPoints = key;
            active.serverID = state.serverID ?? active.serverID;
            active.label = state.label?.name ?? active.label;
        }
    }
    lastStates = states;
}

export function enableReviewLog(): void {
    try {
        getCVATStore().subscribe(onStoreChange);
    } catch (_error) {
        return;
    }
    window.setInterval(() => flush(), FLUSH_EVERY_MS);
    document.addEventListener('visibilitychange', () => {
        if (document.visibilityState === 'hidden') {
            closeVisit(performance.timeOrigin + performance.now());
            flush(true);
        }
    });
    window.addEventListener('pagehide', () => {
        closeVisit(performance.timeOrigin + performance.now());
        flush(true);
    });
}
