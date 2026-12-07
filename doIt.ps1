$env:SOCCER_HOMOGRAPHY_WEB_PASSWORD = "choose-a-password"
$env:SOCCER_HOMOGRAPHY_WEB_SECRET_KEY = (uv run python -c "import secrets; print(secrets.token_hex(32))")
Push-Location "$PSScriptRoot\src\soccer_homography\web\frontend"
npm ci
npm run typecheck
npm run build
Pop-Location
uv run soccer-homography