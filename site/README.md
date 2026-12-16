# getdotlet.com

Static landing page for Dotlet, hosted on Cloudflare Pages. No build step.

- `index.html`: the page. The demo form posts to a Google Apps Script web app that adds a row to a Google Sheet (script: `../forms/google-sheets-apps-script.js`).
- `thanks.html`: shown after a request when JavaScript is off.
- `_headers`: security headers; Cloudflare Pages reads this file as is. It allows script.google.com for the form.
- Icons: `favicon.ico`, `favicon-32.png`, `apple-touch-icon.png`.

To deploy: Cloudflare dashboard, Workers & Pages, project `getdotlet`, Create deployment, upload this folder
(leave out this README). Form submissions arrive as rows in the Google Sheet and by email to the sheet's owner.
