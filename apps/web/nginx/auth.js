// Sign-in for the web app: one shared account, remembered in a signed cookie.
import crypto from 'crypto';

const COOKIE = 'voice_studio_session';
const MAX_AGE_SEC = 30 * 24 * 3600;

const username = process.env.WEB_USERNAME || 'admin';
const password = process.env.WEB_PASSWORD || '';
// Nothing is stored on the server: changing the account or the key signs everyone out.
const secret = hmac(process.env.ENGINE_API_KEY || '', JSON.stringify([username, password]));

function hmac(key, text) {
    return crypto.createHmac('sha256', key).update(text).digest('hex');
}

// Comparing keyed digests keeps the timing independent of where the values differ.
function same(a, b) {
    return hmac(secret, a) === hmac(secret, b);
}

function sign(expires) {
    return expires + '.' + hmac(secret, 'session ' + expires);
}

function now() {
    return Math.floor(Date.now() / 1000);
}

/** "1" when the request carries a valid session cookie, otherwise empty. Used by js_set. */
function valid(r) {
    const token = r.variables['cookie_' + COOKIE] || '';
    const expires = token.split('.')[0];
    return /^\d{1,12}$/.test(expires) && Number(expires) > now() && same(token, sign(expires)) ? '1' : '';
}

function respond(r, status, body) {
    r.headersOut['Cache-Control'] = 'no-store';
    if (body) r.headersOut['Content-Type'] = 'application/json';
    r.return(status, body ? JSON.stringify(body) : undefined);
}

function setCookie(r, value, maxAge) {
    const https = r.headersIn['X-Forwarded-Proto'] === 'https'
        || (r.headersIn.Origin || '').toLowerCase().startsWith('https:');
    r.headersOut['Set-Cookie'] = [COOKIE + '=' + value + '; Path=/; Max-Age=' + maxAge
        + '; HttpOnly; SameSite=Strict' + (https ? '; Secure' : '')];
}

function login(r) {
    if (r.method !== 'POST') return respond(r, 405, { detail: 'Use POST' });
    let body = null;
    try {
        body = JSON.parse(r.requestText);
    } catch (e) {
        // Handled below together with JSON that is not an object.
    }
    if (!body || typeof body.username !== 'string' || typeof body.password !== 'string') {
        return respond(r, 400, { detail: 'Expected username and password' });
    }
    const usernameOk = same(body.username, username);
    const passwordOk = same(body.password, password);
    if (!password || !usernameOk || !passwordOk) {
        r.warn('sign-in failed');
        return respond(r, 401, { detail: 'Wrong user name or password' });
    }
    setCookie(r, sign(now() + MAX_AGE_SEC), MAX_AGE_SEC);
    respond(r, 204);
}

function logout(r) {
    if (r.method !== 'POST') return respond(r, 405, { detail: 'Use POST' });
    setCookie(r, '', 0);
    respond(r, 204);
}

function session(r) {
    respond(r, 200, { signed_in: valid(r) === '1' });
}

export default { valid, login, logout, session };
