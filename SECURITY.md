# Security policy

## Reporting a vulnerability

Please do not open a public issue. Use **Security → Report a vulnerability** on the GitHub repository. If that button is missing, open an issue that says only that you have a security report, and the maintainer will arrange a private channel.

Only the latest version on `main` receives fixes.

## What the application protects against

| Threat | Protection |
|---|---|
| Others on the network | Binds to `127.0.0.1`. Any other address needs `MPA_API_TOKEN` or an explicit override flag. Hosted mode does not start without a token. |
| Malicious websites open in your browser | Requests with an unknown `Host` (DNS rebinding) or a foreign `Origin` (cross-site posts) are refused. |
| Malicious model files | `.skops` and PyTorch `.zip` files load only if every type is on an allow-list. Pickle/joblib files can run any code: they are refused unless you tick the trust box, and always refused in hosted mode. |
| Runaway jobs | Each job is a separate process with a memory limit, a time limit and cancellation. |
| Malicious file names and oversized uploads | Server-chosen paths, extension and content checks, size limits. |

## What it does not protect against

- **Anyone with the token can do everything.** There is one token and no user accounts. Give it only to people you would let use the machine.
- **A model file you marked as trusted** runs with your permissions. Job processes are not sandboxed from the file system.
- The token is sent with every request, so use HTTPS for anything beyond your own machine (DEPLOYMENT_GUIDE.md).
