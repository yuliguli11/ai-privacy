# getdotlet.com

A one-page site that explains Dotlet and collects demo requests. It is plain HTML, so there is nothing to build.

- `index.html`: the page, including the demo request form.
- `thanks.html`: shown after a request is sent if the visitor's browser has JavaScript turned off. Otherwise the confirmation appears on the page.
- `../netlify.toml`: tells Netlify to publish this folder.

## Put it online (Netlify, free plan)

1. Sign up at netlify.com with your GitHub account.
2. **Add new site → Import an existing project → GitHub**, choose `yuliguli11/ai-privacy` and the branch that holds this folder. Netlify reads `netlify.toml`, so leave the build settings empty, then click **Deploy**.
3. Turn on form collection: **Site configuration → Forms → Enable form detection**, then **Deploys → Trigger deploy** once so Netlify finds the form.
4. Get an email for each request: **Forms → Form notifications → Add notification → Email notification**, form `demo`, address getdotlet@gmail.com.
5. Connect your domain: **Domain management → Add a domain → getdotlet.com**, then follow Netlify's instructions to update the DNS records at the registrar where you bought the domain. HTTPS is set up automatically, usually within an hour.
6. Test it: submit the form once yourself and check it appears under **Forms → demo** and in your inbox.

All requests are listed under **Forms** in Netlify, and can be downloaded as a CSV file. The free plan includes 100 form submissions a month.

## Measuring demand

Netlify Forms counts requests. To also see how many people visit, add a privacy-friendly analytics tool such as Plausible or Simple Analytics, or Netlify's own analytics (paid). Then you can track the share of visitors who request a demo.
