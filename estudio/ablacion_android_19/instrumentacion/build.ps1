$ErrorActionPreference='Stop'
$w=$PSScriptRoot
$sdk=$env:ANDROID_HOME
$tools="$sdk/build-tools/35.0.0"
$lib="$sdk/platforms/android-35/android.jar"
$jdk=$env:JAVA_HOME
if (!$sdk -or !$jdk -or !$env:BRAILLE_TEST_STORE -or !$env:BRAILLE_TEST_PASS) {throw 'Falta configurar el SDK, JDK o la firma de prueba'}
$ks=(Resolve-Path -LiteralPath $env:BRAILLE_TEST_STORE).Path
function Assert-ToolSuccess { if ($LASTEXITCODE -ne 0) {throw "Error $LASTEXITCODE"}}
New-Item -ItemType Directory -Path "$w/assets","$w/classes" -Force | Out-Null
Copy-Item -LiteralPath "$w/protocol.py" -Destination "$w/assets/protocol.py" -Force
if(!(Test-Path "$w/check.jar") -or (Get-Item "$w/Test19.java").LastWriteTime -gt (Get-Item "$w/check.jar").LastWriteTime) {
 & "$jdk/bin/javac.exe" -encoding UTF-8 -source 8 -target 8 -classpath $lib -d "$w/classes" "$w/Test19.java"
 Assert-ToolSuccess
 & "$jdk/bin/jar.exe" cf "$w/test.jar" -C "$w/classes" .
 Assert-ToolSuccess
 & "$tools/d8.bat" --lib $lib --min-api 28 --output "$w/check.jar" "$w/test.jar"
 Assert-ToolSuccess
}
& "$tools/aapt2.exe" link -I $lib --manifest "$w/AndroidManifest.xml" -A "$w/assets" -o "$w/unsigned.apk"
Assert-ToolSuccess
Add-Type -AssemblyName System.IO.Compression.FileSystem
$apk=[IO.Compression.ZipFile]::Open("$w/unsigned.apk",[IO.Compression.ZipArchiveMode]::Update)
$dex=[IO.Compression.ZipFile]::OpenRead("$w/check.jar")
try {foreach($entry in $dex.Entries){
 $a=$entry.Open(); $b=$apk.CreateEntry($entry.FullName).Open()
 try {$a.CopyTo($b)} finally {$a.Dispose();$b.Dispose()}
}} finally {$dex.Dispose(); $apk.Dispose()}
& "$tools/zipalign.exe" -f 4 "$w/unsigned.apk" "$w/test.aligned.apk"
Assert-ToolSuccess
& "$tools/apksigner.bat" sign --ks $ks --ks-pass env:BRAILLE_TEST_PASS --out "$w/ablation.apk" "$w/test.aligned.apk"
Assert-ToolSuccess
