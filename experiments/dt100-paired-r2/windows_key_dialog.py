"""Collect the user's key in a masked Windows dialog launched from WSL."""
from __future__ import annotations

from base64 import b64encode
from pathlib import Path
from shutil import which
import subprocess

WINDOWS_POWERSHELL = "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
SCRIPT = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
[System.Windows.Forms.Application]::EnableVisualStyles()
$form = New-Object System.Windows.Forms.Form
$form.Text = 'SIMS DT Benchmark - API key'
$form.ClientSize = New-Object System.Drawing.Size(485, 132)
$form.StartPosition = 'CenterScreen'
$form.FormBorderStyle = 'FixedDialog'
$form.MaximizeBox = $false
$form.MinimizeBox = $false
$form.ShowInTaskbar = $true
$form.TopMost = $true
$label = New-Object System.Windows.Forms.Label
$label.Text = 'Enter the API key for your selected provider. The value is masked and is not saved.'
$label.AutoSize = $true
$label.Location = New-Object System.Drawing.Point(14, 15)
$inputBox = New-Object System.Windows.Forms.TextBox
$inputBox.Location = New-Object System.Drawing.Point(14, 44)
$inputBox.Width = 454
$inputBox.UseSystemPasswordChar = $true
$inputBox.MaxLength = 512
$ok = New-Object System.Windows.Forms.Button
$ok.Text = 'Run'
$ok.Location = New-Object System.Drawing.Point(306, 87)
$ok.Width = 76
$ok.Enabled = $false
$cancel = New-Object System.Windows.Forms.Button
$cancel.Text = 'Cancel'
$cancel.Location = New-Object System.Drawing.Point(392, 87)
$cancel.Width = 76
$cancel.DialogResult = [System.Windows.Forms.DialogResult]::Cancel
$form.AcceptButton = $ok
$form.CancelButton = $cancel
$inputBox.add_TextChanged({ $ok.Enabled = $inputBox.TextLength -gt 0 })
$ok.add_Click({
    if ($inputBox.Text -cmatch '\A[\x21-\x7E]{1,512}\z') {
        $form.DialogResult = [System.Windows.Forms.DialogResult]::OK
    } else {
        [void][System.Windows.Forms.MessageBox]::Show(
            $form, 'Paste the key without surrounding spaces or line breaks.', 'Invalid key')
    }
})
$form.Controls.AddRange(@($label, $inputBox, $ok, $cancel))
$form.Add_Shown({ [void]$inputBox.Focus() })
try {
    if ($form.ShowDialog() -ne [System.Windows.Forms.DialogResult]::OK) { exit 20 }
    [Console]::Write($inputBox.Text)
} finally {
    $inputBox.Clear()
    $form.Dispose()
}
"""


class KeyDialogError(RuntimeError):
    """An operational error or an explicit cancellation; never contains the key."""


def prompt_windows_key() -> str:
    executable = which("powershell.exe")
    if executable is None and Path(WINDOWS_POWERSHELL).is_file():
        executable = WINDOWS_POWERSHELL
    if executable is None:
        raise KeyDialogError("Windows PowerShell is not accessible from this WSL session.")
    script_arg = b64encode(SCRIPT.encode("utf-16le")).decode("ascii")
    try:
        result = subprocess.run(
            [executable, "-NoLogo", "-NoProfile", "-NonInteractive", "-STA", "-EncodedCommand", script_arg],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=300,
        )
    except (OSError, subprocess.TimeoutExpired):
        raise KeyDialogError("Could not open the Windows key dialog, or it timed out.") from None
    if result.returncode == 20:
        raise KeyDialogError("Cancelled. No model request was sent.")
    if result.returncode != 0:
        raise KeyDialogError("The Windows key dialog failed. No model request was sent.")
    raw = result.stdout
    if not 1 <= len(raw) <= 512 or any(not 33 <= byte <= 126 for byte in raw):
        raise KeyDialogError("The Windows key dialog did not return a valid key.")
    return raw.decode("ascii")
