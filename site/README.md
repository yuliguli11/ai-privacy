# getdotlet.com

Static landing page for Dotlet, hosted on Cloudflare Pages. No build step.

- `index.html`: the page. The demo form posts to Formspree (`action="https://formspree.io/f/<id>"`).
- `thanks.html`: shown after a request when JavaScript is off.
- `_headers`: security headers; Cloudflare Pages reads this file as is. It allows formspree.io for the form.
- Icons: `favicon.ico`, `favicon-32.png`, `apple-touch-icon.png`.

To deploy: Cloudflare dashboard, Workers & Pages, project `getdotlet`, Create deployment, upload this folder
(leave out this README). Form submissions arrive in Formspree and by email to the account owner.
