; Inno Setup script for Video Upscaler & Enhancer
; Builds Setup.exe from the PyInstaller onedir output in dist\VideoUpscaler
; Author: Anas

#define MyAppName "Video Upscaler & Enhancer"
#define MyAppVersion "1.0"
#define MyAppPublisher "Anas Shikh Al Srojieh"
#define MyAppURL "https://www.linkedin.com/in/anas-srojea/"
#define MyAppExeName "VideoUpscaler.exe"

[Setup]
AppId={{A2C7F0E2-9B4D-4E1A-8C3F-VIDEOUPSCALER01}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
OutputDir=installer_output
OutputBaseFilename=VideoUpscaler-Setup
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
; The bundle (torch + CUDA) is large; require enough free space.
PrivilegesRequired=admin

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; GroupDescription: "Additional icons:"

[Files]
Source: "dist\VideoUpscaler\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{group}\Uninstall {#MyAppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "Launch {#MyAppName}"; Flags: nowait postinstall skipifsilent
