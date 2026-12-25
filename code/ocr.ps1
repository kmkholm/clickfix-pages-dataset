param([string]$Dir, [int]$K, [int]$N)
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType = WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType = WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics, ContentType = WindowsRuntime]
$as = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
function Wait-Op($op, $type) { $t = $as.MakeGenericMethod($type).Invoke($null, @($op)); $t.Wait(-1) | Out-Null; $t.Result }
$lang = New-Object Windows.Globalization.Language 'en-US'
$eng = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($lang); if ($null -eq $eng) { $eng = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages() }
$out = @{}; $files = Get-ChildItem $Dir -Filter *.png | Sort-Object Name; $i = 0
foreach ($f in $files) {
  if ($i++ % $N -ne $K) { continue }
  $sf = Wait-Op ([Windows.Storage.StorageFile]::GetFileFromPathAsync($f.FullName)) ([Windows.Storage.StorageFile])
  $st = Wait-Op ($sf.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
  $de = Wait-Op ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($st)) ([Windows.Graphics.Imaging.BitmapDecoder])
  $bm = Wait-Op ($de.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
  $out[$f.BaseName] = (Wait-Op ($eng.RecognizeAsync($bm)) ([Windows.Media.Ocr.OcrResult])).Text; $st.Dispose()
}
[IO.File]::WriteAllText((Join-Path (Split-Path $Dir) "ocr_$K.json"), ($out | ConvertTo-Json -Compress), (New-Object Text.UTF8Encoding $false)); "$K : $($out.Count) images, engine $($eng.RecognizerLanguage.LanguageTag)"
