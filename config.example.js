// Copy to `config.js` and customize for your deployment.
// This file is loaded by `index.html` (data collection).
//
// Public upload endpoint (e.g. Cloud Run URL). If unset, the page will try localhost.
// Example: "https://your-service-xyz.a.run.app/save"
window.CROWDSOURCE_UPLOAD_URL = "";

// Optional shared secret header for your upload service (NOT secure if you make this public).
// Prefer server-side abuse controls (rate limiting, captcha, etc.) instead of embedding secrets.
window.CROWDSOURCE_UPLOAD_API_KEY = "";

// Optional namespace/folder used by the upload service to group uploads.
window.CROWDSOURCE_UPLOAD_FOLDER = "public";

