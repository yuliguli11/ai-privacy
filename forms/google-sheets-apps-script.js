/**
 * Dotlet demo requests -> Google Sheet (+ an email to the sheet's owner).
 *
 * Setup: open the Google Sheet, Extensions > Apps Script, replace everything with this file,
 * then Deploy > New deployment > Web app, Execute as: Me, Who has access: Anyone.
 * Copy the Web app URL (ends in /exec) into the form's action in site/index.html.
 */
const SHEET_NAME = 'Requests';
const HEADERS = ['Received', 'Name', 'Email', 'Organisation', 'Type of organisation', 'What they want to find out'];
const NOTIFY = true; // set to false to stop the email for each request

function doPost(e) {
  const p = (e && e.parameter) || {};
  // Bots fill the hidden honeypot field; pretend it worked and drop it.
  if (p._gotcha) return json({ ok: true });
  // Keep text short and stop it being read as a spreadsheet formula.
  const clean = v => String(v || '').slice(0, 2000).replace(/^[=+\-@\t\r]/, "'$&");
  const row = [new Date(), clean(p.name), clean(p.email), clean(p.organisation), clean(p.org_type), clean(p.goal)];
  if (!row[1] || !row[2]) return json({ ok: false, error: 'missing name or email' });

  const lock = LockService.getScriptLock();
  lock.waitLock(10000);
  try {
    const ss = SpreadsheetApp.getActiveSpreadsheet();
    const sheet = ss.getSheetByName(SHEET_NAME) || ss.insertSheet(SHEET_NAME);
    if (sheet.getLastRow() === 0) sheet.appendRow(HEADERS);
    sheet.appendRow(row);
  } finally {
    lock.releaseLock();
  }

  if (NOTIFY) {
    MailApp.sendEmail(
      Session.getEffectiveUser().getEmail(),
      'New Dotlet demo request: ' + row[3],
      'Name: ' + row[1] + '\nEmail: ' + row[2] + '\nOrganisation: ' + row[3] +
      '\nType: ' + row[4] + '\n\nWhat they want to find out:\n' + (row[5] || '(left blank)') +
      '\n\nAll requests: ' + SpreadsheetApp.getActiveSpreadsheet().getUrl()
    );
  }
  return json({ ok: true });
}

function json(obj) {
  return ContentService.createTextOutput(JSON.stringify(obj)).setMimeType(ContentService.MimeType.JSON);
}
