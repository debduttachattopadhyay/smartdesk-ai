# Live GitHub ticketing setup

Until these steps are done, SmartDesk AI saves tickets to a local mock file.

## 1. Create a private repository

Go to https://github.com/new and name it `smartdesk-tickets`. Keep it **private**, because tickets
contain employee email addresses.

## 2. Create a token

Go to https://github.com/settings/personal-access-tokens/new and set:

- **Repository access:** *Only select repositories*, then `smartdesk-tickets`
- **Permissions:** under *Repository permissions*, set **Issues** to **Read and write**

Copy the token when GitHub shows it. Don't share it or paste it into a chat.

## 3. Edit `.env`

Open the file in PowerShell:

```powershell
notepad "C:\Users\debdu\OneDrive\Desktop\smartdesk-ai\.env"
```

Change the three lines under `# --- Ticketing ---` to the following, with your own values and no `# `
in front:

```ini
TICKET_BACKEND=github
GITHUB_TOKEN=github_pat_your_token
GITHUB_REPO=your-username/smartdesk-tickets
```

`GITHUB_REPO` is just `owner/name`, not the full web address.

Save with **Ctrl+S**. Make sure the file is `.env`, not `.env.example`.

The project folder is in OneDrive, so `.env` syncs to your OneDrive account. To avoid that, set
`GITHUB_TOKEN` as a Windows environment variable and leave its line in `.env` commented out.

### If your changes don't seem to be saved

The likeliest cause is an unsaved tab in VS Code. A dot (●) instead of an ✕ on a tab means it isn't saved.

1. Open the exact file. If you already edited it in VS Code, this should bring up that tab with your changes:

   ```powershell
   code "C:\Users\debdu\OneDrive\Desktop\smartdesk-ai\.env"
   ```

2. Check the three lines under `# --- Ticketing ---`. They need your own values and no `# ` in front.
3. Click inside that tab and press **Ctrl+S**. The dot should disappear.
4. Confirm it saved. This should show the time you saved, not 12/15/2026 12:00:21 AM (when the file was created):

   ```powershell
   (Get-Item "C:\Users\debdu\OneDrive\Desktop\smartdesk-ai\.env" -Force).LastWriteTime
   ```

## 4. Run the live check

```powershell
cd "C:\Users\debdu\OneDrive\Desktop\smartdesk-ai"
& "$HOME\.venvs\smartdesk-ai\Scripts\python.exe" -m app.tickets.check_github
```

It files one test issue, looks it up by email, adds a comment, then closes it. It stops before filing
anything if the repository is public. Success ends with `GitHub ticketing works on ...`.

| Message | Fix |
|---|---|
| `Set GITHUB_TOKEN and GITHUB_REPO in .env first` | `.env` isn't saved, or the lines still start with `# ` |
| `GitHub returned 401` | The token is wrong or expired |
| `GitHub returned 403` | The token needs **Issues: Read and write** |
| `GitHub returned 404` | `GITHUB_REPO` is wrong, or the token can't access that repository |
| `GitHub returned 410` | Issues are turned off in the repository's settings |

## 5. Restart the app

Stop the running app first (Ctrl+C in its window, or end its process), then:

```powershell
powershell -ExecutionPolicy Bypass -File .\start.ps1
```

http://localhost:8000/health should now show `"ticket_backend":"github"`.

The sample tickets for Alice and Bob exist only in the mock file, so they won't appear. To demo choosing
between several tickets, file two under the same email.
