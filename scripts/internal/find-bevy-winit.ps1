$base = "$env:USERPROFILE\.cargo\registry\src"
Get-ChildItem -Path $base -Directory | ForEach-Object {
    Get-ChildItem -Path $_.FullName -Directory -Filter 'bevy_winit*' -ErrorAction SilentlyContinue
} | Select-Object -ExpandProperty FullName
