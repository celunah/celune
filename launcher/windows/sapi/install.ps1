# SPDX-License-Identifier: Apache-2.0
#Requires -RunAsAdministrator
[CmdletBinding(DefaultParameterSetName = 'Install', SupportsShouldProcess)]
param(
    [Parameter(Mandatory, ParameterSetName = 'Install')]
    [string] $Dll,
    [Parameter(Mandatory, ParameterSetName = 'Remove')]
    [switch] $Remove,
    [ValidateSet('x64', 'x86')]
    [string] $Architecture = 'x64'
)
$ErrorActionPreference = 'Stop'
if (-not [Environment]::Is64BitProcess) { throw 'Use a 64-bit PowerShell console.' }
$clsid = '{4115E86B-746E-4C79-B278-91886A028206}'
$comPath = "SOFTWARE\Classes\CLSID\$clsid"
$voicePath = 'SOFTWARE\Microsoft\Speech\Voices\Tokens\Celune'
$tokenId = "HKEY_LOCAL_MACHINE\$voicePath"
$displayName = 'Celune (SAPI5, 48 kHz)'
$root = Join-Path $env:ProgramFiles "Celune SAPI\$Architecture"
$target = Join-Path $root 'CeluneSapi.dll'
$view = if ($Architecture -eq 'x64') { 'Registry64' } else { 'Registry32' }
$machine = [Microsoft.Win32.RegistryKey]::OpenBaseKey('LocalMachine', $view)
$profile = [Microsoft.Win32.RegistryKey]::OpenBaseKey('CurrentUser', $view)
try {
    $oldCom = $machine.OpenSubKey("$comPath\InprocServer32")
    $oldToken = $machine.OpenSubKey($voicePath)
    try {
        if ($oldCom -and $oldCom.GetValue('') -ne $target) {
            throw 'The Celune COM class is registered to another DLL.'
        }
        if ($oldToken -and $oldToken.GetValue('CLSID') -ne $clsid) {
            throw 'The Celune voice token belongs to another engine.'
        }
        $saved = if ($oldToken) { $oldToken.GetValue('FallbackTokenId') }
    }
    finally {
        if ($oldCom) { $oldCom.Dispose() }
        if ($oldToken) { $oldToken.Dispose() }
    }
    $defaults = $profile.OpenSubKey('SOFTWARE\Microsoft\Speech\Voices')
    try { $defaultToken = if ($defaults) { $defaults.GetValue('DefaultTokenId') } }
    finally { if ($defaults) { $defaults.Dispose() } }
    if ($Remove) {
        if ($defaultToken -eq $tokenId) { throw 'Select another SAPI 5 voice before uninstalling.' }
        if ($PSCmdlet.ShouldProcess("Celune SAPI ($Architecture)", 'Unregister voice and COM class')) {
            $machine.DeleteSubKeyTree($voicePath, $false)
            $machine.DeleteSubKeyTree($comPath, $false)
        }
        return
    }

    $source = (Resolve-Path -LiteralPath $Dll).ProviderPath
    $binary = [System.IO.BinaryReader]::new([System.IO.File]::OpenRead($source))
    try {
        if ($binary.ReadUInt16() -ne 0x5a4d) { throw 'Not a Windows DLL.' }
        $binary.BaseStream.Position = 0x3c
        $binary.BaseStream.Position = $binary.ReadUInt32()
        if ($binary.ReadUInt32() -ne 0x4550) { throw 'Invalid PE header.' }
        $expected = if ($Architecture -eq 'x64') { 0x8664 } else { 0x14c }
        if ($binary.ReadUInt16() -ne $expected) { throw 'DLL architecture does not match the registry view.' }
    }
    finally { $binary.Dispose() }

    if (-not $PSCmdlet.ShouldProcess("Celune SAPI ($Architecture)", 'Install selectable voice')) { return }
    foreach ($path in @((Split-Path $root -Parent), $root, $target)) {
        $entry = Get-Item -LiteralPath $path -ErrorAction SilentlyContinue
        if ($entry -and ($entry.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw "Installation path is a reparse point: $path"
        }
    }
    New-Item -ItemType Directory -Path $root -Force | Out-Null
    if ($source -ne $target) { Copy-Item -LiteralPath $source -Destination $target -Force }

    $server = $machine.CreateSubKey("$comPath\InprocServer32")
    try {
        $server.SetValue('', $target)
        $server.SetValue('ThreadingModel', 'Both')
    }
    finally { $server.Dispose() }

    $voice = $machine.CreateSubKey($voicePath)
    try {
        $voice.SetValue('', $displayName)
        $voice.SetValue('809', $displayName)
        $voice.SetValue('409', $displayName)
        $voice.SetValue('CLSID', $clsid)
        if (-not $saved -and $defaultToken -and $defaultToken -ne $tokenId) {
            $voice.SetValue('FallbackTokenId', $defaultToken)
        }
        $attributes = $voice.CreateSubKey('Attributes')
        try {
            $attributes.SetValue('Name', $displayName)
            $attributes.SetValue('Language', '809;409')
            $attributes.SetValue('Vendor', 'Celune')
        }
        finally { $attributes.Dispose() }
    }
    finally { $voice.Dispose() }
    Write-Output "Registered Celune SAPI ($Architecture). The default voice was not changed."
}
finally {
    $profile.Dispose()
    $machine.Dispose()
}
