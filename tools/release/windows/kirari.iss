; Windows installer (Inno Setup 6): tools/release/package-windows.ps1 prepares it, release-windows.yml runs it.
;   ISCC /DSource=<kirari-windows-x64 folder> /DAppVer=0.7.0 /DOutput=<folder> kirari.iss
; Installation for the current user only (no administrator rights), in their programs folder. "Open with" and the
; default player stay the player's choice at first launch; the portable zip is still offered alongside.
#ifndef Source
  #error "Source: the player folder (kirari.exe and its DLLs)"
#endif
#ifndef AppVer
  #define AppVer "0.0.0"
#endif
#ifndef Output
  #define Output "."
#endif

[Setup]
AppId={{6F1D2B7A-3C4E-4D5A-9B8E-1A2C3D4E5F60}
AppName=Kirari Player
AppVersion={#AppVer}
AppPublisher=Ta2b
DefaultDirName={localappdata}\Programs\Kirari Player
; The AppId comes from the player before Kirari: the folder of a previous installation is not reused.
UsePreviousAppDir=no
DefaultGroupName=Kirari Player
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir={#Output}
OutputBaseFilename=kirari-windows-x64-setup
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
UninstallDisplayIcon={app}\kirari.exe
SetupIconFile=kirari.ico
DisableProgramGroupPage=yes

; The setup follows the Windows display language; English, listed first, is the fallback for any other.
[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "french"; MessagesFile: "compiler:Languages\French.isl"

[CustomMessages]
english.RemoveDataQuestion=Also remove the player's settings, downloaded engines and caches?
english.RemoveDataSize=They can take several GB. No: they stay for a future installation.
french.RemoveDataQuestion=Supprimer aussi les réglages, les moteurs téléchargés et les caches du lecteur ?
french.RemoveDataSize=Ils peuvent occuper plusieurs Go. Non : ils restent pour une prochaine installation.

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; Flags: unchecked

[Files]
Source: "{#Source}\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion

[Icons]
Name: "{autoprograms}\Kirari Player"; Filename: "{app}\kirari.exe"
Name: "{autodesktop}\Kirari Player"; Filename: "{app}\kirari.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\kirari.exe"; Description: "{cm:LaunchProgram,Kirari Player}"; Flags: nowait postinstall skipifsilent

[UninstallRun]
; The "Open with" associations and the default player set by the player (HKCU) leave with it.
Filename: "{app}\kirari.exe"; Parameters: "--unregister"; Flags: runhidden waituntilterminated skipifdoesntexist; RunOnceId: "kirari-unregister"

[Code]
// The player's update (src/app/play/system/update_install.h) starts this setup silent as the player closes,
// with /KIRARIWAIT=<its process id>: the files are only replaced once that process has ended, a minute at most.
function OpenProcess(dwDesiredAccess: Cardinal; bInheritHandle: Boolean; dwProcessId: Cardinal): THandle;
  external 'OpenProcess@kernel32.dll stdcall';
function WaitForSingleObject(hHandle: THandle; dwMilliseconds: Cardinal): Cardinal;
  external 'WaitForSingleObject@kernel32.dll stdcall';
function CloseHandle(hObject: THandle): Boolean;
  external 'CloseHandle@kernel32.dll stdcall';

function InitializeSetup(): Boolean;
var
  Pid: Integer;
  Process: THandle;
begin
  Result := True;
  Pid := StrToIntDef(ExpandConstant('{param:KIRARIWAIT|0}'), 0);
  if Pid <= 0 then
    exit;
  // SYNCHRONIZE: enough to wait for the end of the process.
  Process := OpenProcess($00100000, False, Pid);
  if Process = 0 then
    exit;
  WaitForSingleObject(Process, 60000);
  CloseHandle(Process);
end;

// The player's data is not in {app}: settings and logs (%APPDATA%\kirari), kernel verdicts, derived models
// and caches (%LOCALAPPDATA%\kirari), often several GB. Uninstalling says so and offers to remove them; a
// silent uninstall keeps them.
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Roaming, Local: String;
begin
  if (CurUninstallStep <> usPostUninstall) or UninstallSilent then
    exit;
  Roaming := ExpandConstant('{userappdata}\kirari');
  Local := ExpandConstant('{localappdata}\kirari');
  if not DirExists(Roaming) and not DirExists(Local) then
    exit;
  if MsgBox(CustomMessage('RemoveDataQuestion') + #13#10#13#10 +
            Roaming + #13#10 + Local + #13#10#13#10 +
            CustomMessage('RemoveDataSize'),
            mbConfirmation, MB_YESNO or MB_DEFBUTTON2) = IDYES then
  begin
    DelTree(Roaming, True, True, True);
    DelTree(Local, True, True, True);
  end;
end;
