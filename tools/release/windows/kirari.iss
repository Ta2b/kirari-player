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
// The player updates its folder itself from the zip (src/app/play/system/update_install.h): a file a later
// version added is not in this setup's list. The package's own list, kirari-files.txt, names them; only those
// go, with what an update keeps aside, before the setup's own files.
procedure RemoveUpdatedFiles();
var
  Files: TArrayOfString;
  I: Integer;
  Name: String;
begin
  if not LoadStringsFromFile(ExpandConstant('{app}\kirari-files.txt'), Files) then
    exit;
  for I := 0 to GetArrayLength(Files) - 1 do
  begin
    Name := Trim(Files[I]);
    StringChangeEx(Name, '/', '\', True);
    if (Name = '') or (Pos('..', Name) > 0) or (Pos(':', Name) > 0) or (Copy(Name, 1, 1) = '\') then
      continue;
    DeleteFile(ExpandConstant('{app}\') + Name);
    DeleteFile(ExpandConstant('{app}\') + Name + '.kirari-old');
    DeleteFile(ExpandConstant('{app}\') + Name + '.kirari-bad');
  end;
  DeleteFile(ExpandConstant('{app}\.kirari-update-journal'));
  DelTree(ExpandConstant('{app}\.kirari-update'), True, True, True);
end;

// The player's data is not in {app}: settings and logs (%APPDATA%\kirari), kernel verdicts, derived models
// and caches (%LOCALAPPDATA%\kirari), often several GB. Uninstalling says so and offers to remove them; a
// silent uninstall keeps them.
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Roaming, Local: String;
begin
  if CurUninstallStep = usUninstall then
    RemoveUpdatedFiles();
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
