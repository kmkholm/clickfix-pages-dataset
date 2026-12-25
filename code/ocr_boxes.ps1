param([string]$List, [string]$Out, [int]$K, [int]$N)
# Words of the first 768 pixels of each screenshot with their boxes (pixels of the screenshot), with the reader built into Windows.
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType = WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType = WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics, ContentType = WindowsRuntime]
$as = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
function Wait-Op($op, $type) { $t = $as.MakeGenericMethod($type).Invoke($null, @($op)); $t.Wait(-1) | Out-Null; $t.Result }
$eng = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
$file = "$Out.$K.jsonl"; $done = @{}
if (Test-Path $file) { foreach ($l in [IO.File]::ReadLines($file)) { if ($l -match '^\{"id":"([^"]+)"') { $done[$matches[1]] = 1 } } }
$w = New-Object IO.StreamWriter($file, $true, (New-Object Text.UTF8Encoding $false)); $i = 0; $cnt = 0; $bad = 0
foreach ($p in [IO.File]::ReadAllLines($List)) {
  if ($i++ % $N -ne $K) { continue }
  $id = [IO.Path]::GetFileNameWithoutExtension($p); if ($done.ContainsKey($id)) { continue }
  try {
    $sf = Wait-Op ([Windows.Storage.StorageFile]::GetFileFromPathAsync($p)) ([Windows.Storage.StorageFile])
    $st = Wait-Op ($sf.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
    $de = Wait-Op ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($st)) ([Windows.Graphics.Imaging.BitmapDecoder])
    $tr = New-Object Windows.Graphics.Imaging.BitmapTransform
    $sw = [uint32]($de.PixelWidth * 1.5); $sh = [uint32]($de.PixelHeight * 1.5); $tr.ScaledWidth = $sw; $tr.ScaledHeight = $sh; $tr.InterpolationMode = 'Cubic'
    $b = New-Object Windows.Graphics.Imaging.BitmapBounds; $b.X = 0; $b.Y = 0; $b.Width = $sw; $b.Height = [uint32][math]::Min($sh, 1152); $tr.Bounds = $b
    $bm = Wait-Op ($de.GetSoftwareBitmapAsync([Windows.Graphics.Imaging.BitmapPixelFormat]::Bgra8, [Windows.Graphics.Imaging.BitmapAlphaMode]::Premultiplied, $tr, [Windows.Graphics.Imaging.ExifOrientationMode]::IgnoreExifOrientation, [Windows.Graphics.Imaging.ColorManagementMode]::DoNotColorManage)) ([Windows.Graphics.Imaging.SoftwareBitmap])
    $t = Wait-Op ($eng.RecognizeAsync($bm)) ([Windows.Media.Ocr.OcrResult]); $ln = @(); foreach ($q in $t.Lines) { foreach ($z in $q.Words) { $r = $z.BoundingRect; $ln += ,@($z.Text, [math]::Round($r.X / 1.5), [math]::Round($r.Y / 1.5), [math]::Round($r.Width / 1.5), [math]::Round($r.Height / 1.5)) } }; $st.Dispose()
  } catch { $ln = @(); $bad++ }
  $w.WriteLine('{"id":"' + $id + '","words":' + (ConvertTo-Json @($ln) -Compress -Depth 4) + '}'); $cnt++
  if ($cnt % 200 -eq 0) { $w.Flush() }
}
$w.Close(); "part $K : $cnt read, $bad failed"
