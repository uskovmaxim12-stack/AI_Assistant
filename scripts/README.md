# Windows installer and updater

## First installation or update

Open PowerShell and run:

```powershell
irm https://raw.githubusercontent.com/uskovmaxim12-stack/AI_Assistant/main/scripts/bootstrap.ps1 | iex
```

The bootstrap downloads the updater, which:
- resolves the latest commit on the exact GitHub repository;
- downloads that immutable commit archive over HTTPS;
- installs a versioned copy under %LOCALAPPDATA%\WserfAI;
- creates a user-local Python virtual environment;
- compiles the source and runs a CLI smoke test;
- switches current.txt only after validation;
- keeps previous versions available for rollback;
- creates a Desktop shortcut unless -NoShortcut is used.

No administrator rights are requested. User profile, knowledge database, task history, and audit log remain in %USERPROFILE%\.wserf-ai.

## Security limitation

The updater pins the downloaded archive to the commit SHA returned by GitHub over HTTPS. This is transport and version pinning, not a cryptographic maintainer signature. Do not treat it as protection against compromise of the GitHub account or repository. A signed release manifest is a later hardening task.
