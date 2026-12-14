let fatigueChart = null;
let emotionChart = null;
let fatigueHistory = [];
let updateInterval = null;
let isRecording = false;
let logRefreshCounter = 0;
let navigationRoute = null;
let navigationWatchId = null;
let navigationStepIndex = 0;
let navigationMapsUrl = null;
let lastSpokenNavigationIndex = -1;

document.addEventListener('DOMContentLoaded', function () {
    initFatigueChart();
    initEmotionChart();
    startDataUpdate();
    setupButtonHandlers();
});

function byId(id) {
    return document.getElementById(id);
}

function setText(id, value) {
    const el = byId(id);
    if (el) {
        el.textContent = value;
    }
}

function capitalize(value) {
    if (!value) return '';
    const text = String(value);
    return text.charAt(0).toUpperCase() + text.slice(1);
}

function initFatigueChart() {
    const ctx = byId('fatigueChart');
    if (!ctx) return;

    fatigueChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: [],
            datasets: [{
                label: 'Fatigue Score',
                data: [],
                borderColor: '#1f7a8c',
                backgroundColor: 'rgba(31, 122, 140, 0.12)',
                tension: 0.35,
                fill: true,
                pointRadius: 0
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: {
                    beginAtZero: true,
                    max: 100,
                    grid: { color: 'rgba(21, 33, 45, 0.08)' }
                },
                x: {
                    grid: { display: false }
                }
            },
            plugins: {
                legend: { display: false }
            }
        }
    });
}

function initEmotionChart() {
    const ctx = byId('emotionChart');
    if (!ctx) return;

    emotionChart = new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: ['Neutral', 'Happy', 'Sad', 'Angry', 'Fear', 'Surprise'],
            datasets: [{
                data: [1, 0, 0, 0, 0, 0],
                backgroundColor: [
                    '#5d6d7d',
                    '#1e8f5a',
                    '#4c84c4',
                    '#d84b3b',
                    '#d88716',
                    '#7f56d9'
                ],
                borderWidth: 0
            }]
        },
        options: {
            responsive: true,
            plugins: {
                legend: { position: 'bottom' }
            }
        }
    });
}

function updateDashboardData() {
    axios.get('/api/data')
        .then(response => {
            const data = response.data || {};
            updateMetrics(data);
            addFatigueDataPoint(data.fatigue_score || 0);
            updateEmotionChart(data.emotion || 'neutral');
            updateAlerts();
            maybeUpdateLogs();
            updateConnectionStatus(true);
        })
        .catch(error => {
            console.error('Error fetching data:', error);
            updateConnectionStatus(false);
        });
}

function updateMetrics(data) {
    const fatigueScore = Math.round(data.fatigue_score || 0);
    const fatigueLevel = data.fatigue_level || 'ALERT';
    const alertness = Math.round(data.alertness || 100);
    const phoneConfidence = Math.round((data.phone_confidence || 0) * 100);
    const voiceFeedback = data.voice_feedback || 'Monitoring active. No spoken feedback yet.';
    const activeAlert = data.alert_type || 'None';

    setText('fatigue-score', fatigueScore);
    setText('alertness', alertness);
    setText('ear', Number(data.eye_aspect_ratio || 0).toFixed(2));
    setText('blink-rate', Math.round(data.blink_rate || 0));
    setText('mar', Number(data.mouth_aspect_ratio || 0).toFixed(2));
    setText('yawn-status', data.yawning ? 'Yes' : 'No');
    setText('emotion', capitalize(data.emotion || 'neutral'));
    setText('stress-level', capitalize(data.stress_level || 'low'));
    setText('head-tilt', data.head_tilt ? 'Yes' : 'No');
    setText('looking-away', data.head_turn ? 'Yes' : 'No');
    setText('phone-confidence', `${phoneConfidence}%`);
    setText('phone-confidence-rail', `${phoneConfidence}%`);
    setText('active-alert-inline', activeAlert);
    setText('voice-feedback', voiceFeedback);

    const updatedEl = byId('session-updated');
    if (updatedEl) {
        updatedEl.textContent = new Date().toLocaleTimeString();
    }

    const statusEl = byId('fatigue-status');
    if (statusEl) {
        statusEl.textContent = fatigueLevel;
        statusEl.className = 'status-pill neutral';
        if (fatigueLevel === 'ALERT') {
            statusEl.style.background = 'rgba(30, 143, 90, 0.22)';
        } else if (fatigueLevel === 'TIRED') {
            statusEl.style.background = 'rgba(216, 135, 22, 0.22)';
        } else if (fatigueLevel === 'DROWSY') {
            statusEl.style.background = 'rgba(216, 135, 22, 0.32)';
        } else {
            statusEl.style.background = 'rgba(216, 75, 59, 0.28)';
        }
    }

    const drowsyBadge = byId('drowsy-badge');
    if (drowsyBadge) {
        drowsyBadge.textContent = data.drowsiness ? 'Yes' : 'No';
        drowsyBadge.className = `badge ${data.drowsiness ? 'badge-danger' : 'badge-success'}`;
    }

    const phoneBadge = byId('phone-badge');
    if (phoneBadge) {
        phoneBadge.textContent = data.phone_detected ? 'Yes' : 'No';
        phoneBadge.className = `badge ${data.phone_detected ? 'badge-danger' : 'badge-success'}`;
    }

    const phoneSummaryText = byId('phone-summary-text');
    const phoneSummarySubtext = byId('phone-summary-subtext');
    const phoneSummaryCard = byId('phone-summary-card');
    if (phoneSummaryText && phoneSummarySubtext && phoneSummaryCard) {
        if (data.phone_detected) {
            phoneSummaryText.textContent = 'Detected';
            phoneSummarySubtext.textContent = `Confidence ${phoneConfidence}%`;
            phoneSummaryCard.classList.add('emphasis');
        } else {
            phoneSummaryText.textContent = phoneConfidence >= 20 ? 'Watching' : 'Clear';
            phoneSummarySubtext.textContent = phoneConfidence >= 20
                ? `Possible phone shape ${phoneConfidence}%`
                : 'No phone detected';
            phoneSummaryCard.classList.toggle('emphasis', phoneConfidence >= 20);
        }
    }

    const fill = byId('phone-confidence-fill');
    if (fill) {
        fill.style.width = `${Math.max(0, Math.min(100, phoneConfidence))}%`;
    }
}

function addFatigueDataPoint(score) {
    if (!fatigueChart) return;

    const now = new Date().toLocaleTimeString();
    fatigueHistory.push(score);
    if (fatigueHistory.length > 60) {
        fatigueHistory.shift();
    }

    fatigueChart.data.labels.push(now);
    if (fatigueChart.data.labels.length > 60) {
        fatigueChart.data.labels.shift();
    }

    fatigueChart.data.datasets[0].data = fatigueHistory;
    fatigueChart.update('none');
}

function updateEmotionChart(emotion) {
    if (!emotionChart) return;

    const labels = ['neutral', 'happy', 'sad', 'angry', 'fear', 'surprise'];
    const values = labels.map(label => label === String(emotion || 'neutral').toLowerCase() ? 1 : 0);
    emotionChart.data.datasets[0].data = values;
    emotionChart.update('none');
}

function updateAlerts() {
    axios.get('/api/alerts')
        .then(response => {
            const alerts = response.data || [];
            const container = byId('alerts-container');
            if (!container) return;

            if (alerts.length === 0) {
                container.innerHTML = '<p class="no-alerts">No active alerts</p>';
                return;
            }

            container.innerHTML = '';
            alerts.forEach(alert => {
                const alertEl = document.createElement('div');
                alertEl.className = `alert-item ${alert.severity}`;
                alertEl.innerHTML = `<strong>${capitalize(alert.type)}</strong><div>${alert.message}</div>`;
                container.appendChild(alertEl);
            });
        })
        .catch(error => console.error('Error fetching alerts:', error));
}

function maybeUpdateLogs() {
    logRefreshCounter += 1;
    if (logRefreshCounter % 5 !== 0) {
        return;
    }

    axios.get('/api/logs')
        .then(response => {
            const logs = response.data || [];
            const container = byId('logs-container');
            if (!container) return;

            if (!logs.length) {
                container.innerHTML = '<p>No logs available</p>';
                return;
            }

            container.innerHTML = '';
            logs.slice().reverse().forEach(log => {
                const entry = document.createElement('div');
                entry.className = 'log-entry';
                const message = [
                    `Fatigue ${log.fatigue_score ?? '0'}`,
                    log.phone_detected === 'True' || log.phone_detected === true ? 'phone detected' : null,
                    log.drowsy === 'True' || log.drowsy === true ? 'drowsy' : null,
                    log.yawning === 'True' || log.yawning === true ? 'yawning' : null
                ].filter(Boolean).join(' | ');
                entry.innerHTML = `
                    <div class="timestamp">${log.timestamp || ''}</div>
                    <div class="message">${message || 'Monitoring sample recorded'}</div>
                `;
                container.appendChild(entry);
            });
        })
        .catch(error => console.error('Error fetching logs:', error));
}

function updateConnectionStatus(connected) {
    const statusEl = byId('connection-status');
    if (!statusEl) return;

    statusEl.textContent = connected ? 'Live' : 'Disconnected';
    statusEl.className = `status-pill ${connected ? 'connected' : 'disconnected'}`;
}

function startDataUpdate() {
    updateDashboardData();
    updateInterval = setInterval(updateDashboardData, 1000);
}

function stopDataUpdate() {
    if (updateInterval) {
        clearInterval(updateInterval);
    }
}

function setupButtonHandlers() {
    const recordBtn = byId('record-btn');
    if (recordBtn) {
        recordBtn.addEventListener('click', toggleRecording);
    }

    const screenshotBtn = byId('screenshot-btn');
    if (screenshotBtn) {
        screenshotBtn.addEventListener('click', takeScreenshot);
    }

    const exportBtn = byId('export-btn');
    if (exportBtn) {
        exportBtn.addEventListener('click', exportData);
    }

    const pauseBtn = byId('pause-btn');
    if (pauseBtn) {
        pauseBtn.addEventListener('click', togglePause);
    }

    const navigationStartBtn = byId('navigation-start-btn');
    if (navigationStartBtn) {
        navigationStartBtn.addEventListener('click', startNavigationGuidance);
    }

    const navigationStopBtn = byId('navigation-stop-btn');
    if (navigationStopBtn) {
        navigationStopBtn.addEventListener('click', stopNavigationGuidance);
    }

    const navigationMapsBtn = byId('navigation-maps-btn');
    if (navigationMapsBtn) {
        navigationMapsBtn.addEventListener('click', openNavigationMaps);
    }

    const destinationInput = byId('navigation-destination');
    if (destinationInput) {
        destinationInput.addEventListener('keydown', event => {
            if (event.key === 'Enter') {
                startNavigationGuidance();
            }
        });
    }
}

function getCurrentPosition() {
    return new Promise((resolve, reject) => {
        if (!navigator.geolocation) {
            reject(new Error('Location is not available in this browser.'));
            return;
        }

        navigator.geolocation.getCurrentPosition(resolve, reject, {
            enableHighAccuracy: true,
            timeout: 15000,
            maximumAge: 5000
        });
    });
}

function setNavigationStatus(message, state = 'Idle') {
    setText('navigation-status', message);
    const stateEl = byId('navigation-state');
    if (stateEl) {
        stateEl.textContent = state;
        stateEl.className = `badge ${state === 'Active' ? 'badge-danger' : 'badge-success'}`;
    }
}

function formatNavigationDistance(meters) {
    const value = Number(meters || 0);
    if (value >= 1000) {
        return `${(value / 1000).toFixed(1)} km`;
    }
    return `${Math.round(value)} m`;
}

function formatNavigationDuration(seconds) {
    const minutes = Math.max(1, Math.round(Number(seconds || 0) / 60));
    return `${minutes} min`;
}

async function startNavigationGuidance() {
    const destinationInput = byId('navigation-destination');
    const destination = destinationInput ? destinationInput.value.trim() : '';
    if (!destination) {
        showNotification('Enter a destination first.', 'error');
        setNavigationStatus('Enter a destination.', 'Idle');
        return;
    }

    try {
        setNavigationStatus('Getting current location...', 'Idle');
        const position = await getCurrentPosition();
        setNavigationStatus('Building route...', 'Idle');

        const response = await axios.post('/api/navigation/route', {
            destination,
            current_location: {
                lat: position.coords.latitude,
                lng: position.coords.longitude
            }
        });

        const route = response.data || {};
        if (!route.success) {
            throw new Error(route.message || 'Route could not be created.');
        }

        navigationRoute = route;
        navigationMapsUrl = route.maps_url;
        navigationStepIndex = 0;
        lastSpokenNavigationIndex = -1;
        renderNavigationRoute(route);
        setNavigationStatus(`Route active to ${destination}.`, 'Active');
        speakNavigationStep(0);
        startNavigationWatcher();
    } catch (error) {
        const message = error.response?.data?.message || error.message || 'Navigation failed.';
        setNavigationStatus(message, 'Idle');
        showNotification(message, 'error');
    }
}

function startNavigationWatcher() {
    if (!navigator.geolocation || !navigationRoute) {
        return;
    }

    if (navigationWatchId !== null) {
        navigator.geolocation.clearWatch(navigationWatchId);
    }

    navigationWatchId = navigator.geolocation.watchPosition(
        updateNavigationProgress,
        error => setNavigationStatus(error.message || 'Location update failed.', 'Active'),
        {
            enableHighAccuracy: true,
            timeout: 12000,
            maximumAge: 3000
        }
    );
}

function updateNavigationProgress(position) {
    if (!navigationRoute || !Array.isArray(navigationRoute.steps)) {
        return;
    }

    const steps = navigationRoute.steps;
    const nextIndex = Math.min(navigationStepIndex + 1, steps.length - 1);
    const nextStep = steps[nextIndex];
    if (!nextStep || !nextStep.location) {
        return;
    }

    const distanceToNext = haversineMeters(
        position.coords.latitude,
        position.coords.longitude,
        nextStep.location.lat,
        nextStep.location.lng
    );

    setNavigationStatus(`Next instruction in ${formatNavigationDistance(distanceToNext)}.`, 'Active');

    if (distanceToNext <= 45 && nextIndex !== navigationStepIndex) {
        navigationStepIndex = nextIndex;
        renderNavigationRoute(navigationRoute);
        speakNavigationStep(navigationStepIndex);
    }
}

function haversineMeters(lat1, lng1, lat2, lng2) {
    const earthRadius = 6371000;
    const toRadians = value => value * Math.PI / 180;
    const dLat = toRadians(lat2 - lat1);
    const dLng = toRadians(lng2 - lng1);
    const a = Math.sin(dLat / 2) ** 2
        + Math.cos(toRadians(lat1)) * Math.cos(toRadians(lat2)) * Math.sin(dLng / 2) ** 2;
    return earthRadius * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
}

function renderNavigationRoute(route) {
    setText('navigation-distance', formatNavigationDistance(route.distance_meters));
    setText('navigation-duration', formatNavigationDuration(route.duration_seconds));

    const stepsEl = byId('navigation-steps');
    if (!stepsEl) return;

    stepsEl.innerHTML = '';
    (route.steps || []).slice(0, 12).forEach((step, index) => {
        const item = document.createElement('li');
        item.className = index === navigationStepIndex ? 'active' : '';
        item.textContent = step.instruction;
        stepsEl.appendChild(item);
    });
}

function speakNavigationStep(index) {
    if (!navigationRoute || !navigationRoute.steps || !navigationRoute.steps[index]) {
        return;
    }

    if (lastSpokenNavigationIndex === index) {
        return;
    }

    lastSpokenNavigationIndex = index;
    speakNavigation(navigationRoute.steps[index].instruction);
}

function speakNavigation(text) {
    if (!('speechSynthesis' in window)) {
        showNotification('Browser voice guidance is unavailable.', 'error');
        return;
    }

    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.rate = 0.95;
    utterance.pitch = 1;
    window.speechSynthesis.speak(utterance);
}

function stopNavigationGuidance() {
    if (navigationWatchId !== null && navigator.geolocation) {
        navigator.geolocation.clearWatch(navigationWatchId);
    }

    navigationWatchId = null;
    navigationRoute = null;
    navigationStepIndex = 0;
    lastSpokenNavigationIndex = -1;
    if ('speechSynthesis' in window) {
        window.speechSynthesis.cancel();
    }
    setNavigationStatus('No route active.', 'Idle');
}

function openNavigationMaps() {
    const destinationInput = byId('navigation-destination');
    const destination = destinationInput ? destinationInput.value.trim() : '';
    const fallbackUrl = destination
        ? `https://www.google.com/maps/dir/?api=1&destination=${encodeURIComponent(destination)}&travelmode=driving`
        : null;
    const targetUrl = navigationMapsUrl || fallbackUrl;

    if (!targetUrl) {
        showNotification('Enter a destination first.', 'error');
        return;
    }

    window.open(targetUrl, '_blank', 'noopener,noreferrer');
}

function toggleRecording() {
    const btn = byId('record-btn');

    axios.post('/api/recording', { action: 'toggle' })
        .then(response => {
            isRecording = Boolean(response.data.recording);
            if (!btn) return;

            btn.innerHTML = isRecording
                ? '<span class="icon">STOP</span>Stop Recording'
                : '<span class="icon">REC</span>Start Recording';
        })
        .catch(error => console.error('Error toggling recording:', error));
}

function takeScreenshot() {
    axios.post('/api/screenshot')
        .then(() => {
            showNotification('Screenshot saved successfully.', 'success');
        })
        .catch(() => {
            showNotification('Failed to take screenshot.', 'error');
        });
}

function exportData() {
    axios.get('/api/export')
        .then(response => {
            const dataStr = JSON.stringify(response.data, null, 2);
            const dataBlob = new Blob([dataStr], { type: 'application/json' });
            const url = URL.createObjectURL(dataBlob);
            const link = document.createElement('a');
            link.href = url;
            link.download = `driver_safety_${Date.now()}.json`;
            link.click();
            showNotification('Report exported successfully.', 'success');
        })
        .catch(() => showNotification('Failed to export report.', 'error'));
}

function togglePause() {
    const btn = byId('pause-btn');
    const isPaused = btn ? btn.classList.toggle('paused') : false;

    if (isPaused) {
        if (btn) {
            btn.innerHTML = '<span class="icon">PLAY</span>Resume Updates';
        }
        stopDataUpdate();
    } else {
        if (btn) {
            btn.innerHTML = '<span class="icon">PAUSE</span>Pause Updates';
        }
        startDataUpdate();
    }
}

function showNotification(message, type = 'info') {
    const notification = document.createElement('div');
    notification.className = `notification notification-${type}`;
    notification.textContent = message;
    document.body.appendChild(notification);

    setTimeout(() => {
        notification.remove();
    }, 2600);
}

window.addEventListener('beforeunload', function () {
    stopNavigationGuidance();
    stopDataUpdate();
});
