// Copyright (C) CVAT.ai Corporation
//
// SPDX-License-Identifier: MIT

import React, { useCallback, useEffect, useState } from 'react';
import Button from 'antd/lib/button';
import Drawer from 'antd/lib/drawer';
import Modal from 'antd/lib/modal';
import Space from 'antd/lib/space';
import {
    ExportOutlined,
    ReloadOutlined,
    ThunderboltOutlined,
} from '@ant-design/icons';
import { useDispatch } from 'react-redux';
import { Job } from 'cvat-core-wrapper';
import CVATTooltip from 'components/common/cvat-tooltip';
import { activateObject, changeFrameAsync } from 'actions/annotation-actions';
import { getCVATStore } from 'cvat-store';

const DEFAULT_DASHBOARD_URL = '/autolabel';

export function getAutoLabelDashboardUrl(): string {
    let runtimeOverride: string | null = null;
    try {
        runtimeOverride = window.localStorage.getItem('sual_dashboard_url');
    } catch (_error) {
        runtimeOverride = null;
    }

    const envUrl = (
        typeof process !== 'undefined' &&
        process.env &&
        process.env.REACT_APP_AUTOLABEL_DASHBOARD_URL
    ) || DEFAULT_DASHBOARD_URL;

    return String(runtimeOverride || envUrl || DEFAULT_DASHBOARD_URL).trim().replace(/\/+$/, '');
}

export function buildAutoLabelDashboardUrl(
    taskId?: number | null,
    jobId?: number | null,
): string {
    const params = new URLSearchParams();
    if (typeof taskId === 'number' && Number.isFinite(taskId)) {
        params.set('task_id', String(taskId));
    }
    if (typeof jobId === 'number' && Number.isFinite(jobId)) {
        params.set('job_id', String(jobId));
    }
    const query = params.toString();
    const baseUrl = getAutoLabelDashboardUrl();
    return query ? `${baseUrl}/?${query}` : `${baseUrl}/`;
}

function hasUnsavedJobChanges(jobInstance?: Job): boolean {
    return Boolean(
        jobInstance &&
        typeof jobInstance.annotations?.hasUnsavedChanges === 'function' &&
        jobInstance.annotations.hasUnsavedChanges(),
    );
}

export function openAutoLabelDashboard(
    taskId?: number | null,
    jobId?: number | null,
    jobInstance?: Job,
): void {
    const url = buildAutoLabelDashboardUrl(taskId, jobId);
    if (hasUnsavedJobChanges(jobInstance)) {
        Modal.confirm({
            title: 'Unsaved annotations in CVAT',
            content: (
                'You have unsaved changes in this job. Save in CVAT (Ctrl+S) before uploading ' +
                'auto-labels so your manual edits are preserved. Open Auto Label Dashboard anyway?'
            ),
            okText: 'Open Auto Label',
            cancelText: 'Cancel',
            onOk: () => {
                window.open(url, 'sual_dashboard');
            },
        });
        return;
    }

    window.open(url, 'sual_dashboard');
}

interface Props {
    taskId: number;
    jobId?: number | null;
    jobInstance?: Job;
    variant: 'annotation' | 'task';
}

function AutoLabelButton(props: Readonly<Props>): JSX.Element {
    const {
        taskId,
        jobId,
        jobInstance,
        variant,
    } = props;

    const [drawerOpen, setDrawerOpen] = useState(false);
    const [hasOpened, setHasOpened] = useState(false);
    const [uploadCompleted, setUploadCompleted] = useState(false);

    const dashboardUrl = buildAutoLabelDashboardUrl(taskId, jobId);
    const dispatch = useDispatch();

    // Auto QC issue list: jump to the issue's frame and select its box.
    const jumpToObject = useCallback(async (frame: number, serverId: number | null): Promise<void> => {
        setDrawerOpen(false);
        await dispatch(changeFrameAsync(frame) as any);
        if (serverId === null) {
            return;
        }
        const { states } = getCVATStore().getState().annotation.annotations;
        const target = states.find((objectState: any) => objectState.serverID === serverId);
        if (target) {
            dispatch(activateObject(target.clientID, null, null) as any);
        }
    }, [dispatch]);

    useEffect(() => {
        const onMessage = (event: MessageEvent): void => {
            if (event.origin !== window.location.origin) {
                return;
            }
            const { data } = event;
            if (!data || typeof data !== 'object') {
                return;
            }
            if (data.type === 'sual:upload_complete') {
                setUploadCompleted(true);
            } else if (data.type === 'sual:reload_cvat') {
                window.location.reload();
            } else if (data.type === 'sual:goto' && variant === 'annotation' && Number.isInteger(data.frame)) {
                const serverId = Number.isInteger(data.serverId) ? data.serverId : null;
                jumpToObject(data.frame, serverId);
            }
        };
        window.addEventListener('message', onMessage);
        return () => window.removeEventListener('message', onMessage);
    }, [jumpToObject, variant]);

    const openDrawer = useCallback(() => {
        setHasOpened(true);
        setDrawerOpen(true);
    }, []);

    const handleClick = useCallback(() => {
        if (hasUnsavedJobChanges(jobInstance)) {
            Modal.confirm({
                title: 'Unsaved annotations in CVAT',
                content: (
                    'You have unsaved changes in this job. Save in CVAT (Ctrl+S) before uploading ' +
                    'auto-labels so your manual edits are preserved. Open Auto Label anyway?'
                ),
                okText: 'Open Auto Label',
                cancelText: 'Cancel',
                onOk: openDrawer,
            });
            return;
        }

        openDrawer();
    }, [jobInstance, openDrawer]);

    const handleReloadCvat = useCallback(() => {
        window.location.reload();
    }, []);

    const handleOpenTab = useCallback(() => {
        window.open(dashboardUrl, 'sual_dashboard');
    }, [dashboardUrl]);

    const titleText = jobId ? `Auto Label — Task #${taskId} / Job #${jobId}` : `Auto Label — Task #${taskId}`;

    return (
        <>
            {variant === 'annotation' ? (
                <CVATTooltip overlay='Open Auto Label panel inside CVAT'>
                    <Button
                        type='link'
                        className='cvat-annotation-header-autolabel-button cvat-annotation-header-button'
                        onClick={handleClick}
                    >
                        <ThunderboltOutlined />
                        <span>Auto Label</span>
                    </Button>
                </CVATTooltip>
            ) : (
                <CVATTooltip overlay='Open Auto Label panel inside CVAT'>
                    <Button
                        type='primary'
                        size='middle'
                        icon={<ThunderboltOutlined />}
                        className='cvat-task-page-autolabel-button'
                        onClick={handleClick}
                    >
                        Auto Label
                    </Button>
                </CVATTooltip>
            )}
            <Drawer
                title={titleText}
                placement='right'
                width='min(92vw, 1180px)'
                open={drawerOpen}
                onClose={() => setDrawerOpen(false)}
                destroyOnClose={false}
                zIndex={1050}
                styles={{
                    body: {
                        padding: 0,
                        overflow: 'hidden',
                    },
                }}
                extra={(
                    <Space size='small'>
                        <Button
                            size='small'
                            type={uploadCompleted ? 'primary' : 'default'}
                            icon={<ReloadOutlined />}
                            onClick={handleReloadCvat}
                        >
                            {uploadCompleted ? 'Reload to show new labels' : 'Reload CVAT'}
                        </Button>
                        <Button
                            size='small'
                            icon={<ExportOutlined />}
                            onClick={handleOpenTab}
                        >
                            Open in new tab
                        </Button>
                    </Space>
                )}
            >
                {hasOpened && (
                    <iframe
                        title='Auto Label 3D'
                        src={dashboardUrl}
                        style={{
                            width: '100%',
                            height: '100%',
                            border: 'none',
                            display: 'block',
                        }}
                    />
                )}
            </Drawer>
        </>
    );
}

export default React.memo(AutoLabelButton);
