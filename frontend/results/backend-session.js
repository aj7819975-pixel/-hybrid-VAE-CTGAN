// Reload open dashboards when app.py starts a new process.
(() => {
    const key = 'hybrid-server-instance';
    let instance = sessionStorage.getItem(key);
    let checking = false;
    async function checkBackendSession() {
        if (checking) return;
        checking = true;
        try {
            const response = await fetch('/api/health', {cache: 'no-store', signal: AbortSignal.timeout(4000)});
            if (!response.ok) return; // The standalone saved-results viewer has no live backend.
            const data = await response.json();
            const next = data.server_instance_id;
            if (!next) return;
            sessionStorage.setItem(key, next);
            if (instance && instance !== next) {
                localStorage.removeItem('hybrid-active-job-id');
                window.location.reload();
                return;
            }
            instance = next;
        } catch (_) {
            // Retry when the backend comes back online.
        } finally {
            checking = false;
        }
    }
    checkBackendSession();
    window.setInterval(checkBackendSession, 3000);
})();
