# Text of one picture at a time with the reader built into Windows (same settings as code/ocr2.ps1: first 768 pixels, enlarged 1.5 times). One path per line in, one JSON line out.
[Console]::OutputEncoding = New-Object Text.UTF8Encoding $false
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType = WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType = WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics, ContentType = WindowsRuntime]
$as = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
function Wait-Op($op, $type) { $t = $as.MakeGenericMethod($type).Invoke($null, @($op)); $t.Wait(-1) | Out-Null; $t.Result }
$eng = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
[Console]::Out.WriteLine('"ready"'); [Console]::Out.Flush()
while ($null -ne ($p = [Console]::In.ReadLine())) {
  try {
    $sf = Wait-Op ([Windows.Storage.StorageFile]::GetFileFromPathAsync($p)) ([Windows.Storage.StorageFile])
    $st = Wait-Op ($sf.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
    $de = Wait-Op ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($st)) ([Windows.Graphics.Imaging.BitmapDecoder])
    $tr = New-Object Windows.Graphics.Imaging.BitmapTransform
    $sw = [uint32]($de.PixelWidth * 1.5); $sh = [uint32]($de.PixelHeight * 1.5); $tr.ScaledWidth = $sw; $tr.ScaledHeight = $sh; $tr.InterpolationMode = 'Cubic'
    $b = New-Object Windows.Graphics.Imaging.BitmapBounds; $b.X = 0; $b.Y = 0; $b.Width = $sw; $b.Height = [uint32][math]::Min($sh, 1152); $tr.Bounds = $b
    $bm = Wait-Op ($de.GetSoftwareBitmapAsync([Windows.Graphics.Imaging.BitmapPixelFormat]::Bgra8, [Windows.Graphics.Imaging.BitmapAlphaMode]::Premultiplied, $tr, [Windows.Graphics.Imaging.ExifOrientationMode]::IgnoreExifOrientation, [Windows.Graphics.Imaging.ColorManagementMode]::DoNotColorManage)) ([Windows.Graphics.Imaging.SoftwareBitmap])
    $t = (Wait-Op ($eng.RecognizeAsync($bm)) ([Windows.Media.Ocr.OcrResult])).Text; $st.Dispose()
  } catch { $t = '' }
  [Console]::Out.WriteLine((ConvertTo-Json ([string]$t) -Compress)); [Console]::Out.Flush()
}
