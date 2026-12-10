/**
 * Placement Check Task: data endpoint.
 * Receives one finished run from the experiment page and appends it to the sheet named "trials",
 * one row per trial. A run is identified only by its random ID.
 *
 * Setup: open your Google Sheet > Extensions > Apps Script, replace everything with this file, then
 * Deploy > New deployment > type "Web app" > Execute as: Me > Who has access: Anyone > Deploy.
 * Copy the web-app URL (it ends in /exec) into ENDPOINT at the top of the script in index.html.
 * After any edit to this file: Deploy > Manage deployments > edit > Version: New version > Deploy.
 */
const SHEET_NAME = 'trials';
const MAX_ROWS_PER_RUN = 400;
const MAX_COLS = 80;

function doPost(e) {
  const lock = LockService.getScriptLock();
  lock.waitLock(20000);
  try {
    const data = JSON.parse(e.postData.contents);
    const id = String(data.id || '');
    const cols = data.cols, rows = data.rows;
    if (!/^P[A-Z0-9]{4,12}$/.test(id)) return reply({ ok: false, error: 'bad id' });
    if (!Array.isArray(cols) || !Array.isArray(rows) || !rows.length || rows.length > MAX_ROWS_PER_RUN || cols.length > MAX_COLS) {
      return reply({ ok: false, error: 'bad shape' });
    }
    const ss = SpreadsheetApp.getActiveSpreadsheet();
    const sh = ss.getSheetByName(SHEET_NAME) || ss.insertSheet(SHEET_NAME);
    if (sh.getLastRow() === 0) sh.appendRow(cols.map(clean));

    // The same run sent twice is stored once.
    if (sh.getLastRow() > 1) {
      const found = sh.getRange(2, 1, sh.getLastRow() - 1, 1).createTextFinder(id).matchEntireCell(true).findNext();
      if (found) return reply({ ok: true, duplicate: true });
    }
    const out = rows
      .filter(function (r) { return Array.isArray(r) && r.length === cols.length; })
      .map(function (r) { return r.map(clean); });
    if (!out.length) return reply({ ok: false, error: 'no valid rows' });
    sh.getRange(sh.getLastRow() + 1, 1, out.length, cols.length).setValues(out);
    return reply({ ok: true, rows: out.length });
  } catch (err) {
    return reply({ ok: false, error: String(err) });
  } finally {
    lock.releaseLock();
  }
}

// Opening the URL in a browser shows that the endpoint is live.
function doGet() {
  return reply({ ok: true, note: 'Placement Check Task endpoint is live.' });
}

// Numbers become numbers; any other text is stored as plain text and can never run as a formula.
function clean(v) {
  if (typeof v === 'number') return v;
  const s = String(v === null || v === undefined ? '' : v).slice(0, 5000);
  if (/^-?\d+(\.\d+)?$/.test(s)) return Number(s);
  return /^[=+\-@]/.test(s) ? "'" + s : s;
}

function reply(obj) {
  return ContentService.createTextOutput(JSON.stringify(obj)).setMimeType(ContentService.MimeType.JSON);
}
