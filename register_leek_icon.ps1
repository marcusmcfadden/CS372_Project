$ErrorActionPreference = 'Stop'
$iconPath = Join-Path $PSScriptRoot 'project_ui\leek.ico'
if (-not (Test-Path -LiteralPath $iconPath)) { throw "Icon missing: $iconPath" }
$extensionKey = 'HKCU:\Software\Classes\.leek'
New-Item -Path $extensionKey -Force | Out-Null
$existingType = (Get-Item -LiteralPath $extensionKey).GetValue('')
if ([string]::IsNullOrWhiteSpace($existingType)) {
    $existingType = 'Textleek.Archive'
    Set-Item -LiteralPath $extensionKey -Value $existingType
}
$typeKey = "HKCU:\Software\Classes\$existingType"
New-Item -Path "$typeKey\DefaultIcon" -Force | Out-Null
Set-Item -LiteralPath "$typeKey\DefaultIcon" -Value ('"' + $iconPath + '",0')
New-Item -Path "$extensionKey\DefaultIcon" -Force | Out-Null
Set-Item -LiteralPath "$extensionKey\DefaultIcon" -Value ('"' + $iconPath + '",0')
if (-not ('LeekShellNotify' -as [type])) {
    Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class LeekShellNotify {
    [DllImport("shell32.dll")]
    public static extern void SHChangeNotify(uint eventId, uint flags, IntPtr item1, IntPtr item2);
}
"@
}
[LeekShellNotify]::SHChangeNotify(0x08000000, 0, [IntPtr]::Zero, [IntPtr]::Zero)
Write-Output "Registered .leek icon: $iconPath"
Get-ItemProperty -LiteralPath "$typeKey\DefaultIcon"
