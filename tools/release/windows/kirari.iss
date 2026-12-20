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
; The setup file's own version resource (AppVer is numeric: project() in CMakeLists.txt).
VersionInfoVersion={#AppVer}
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

[InstallDelete]
; A setup run over a copy the player updated starts afresh: no rollback or trial of the player's own
; updates resumes over the files it installs (src/app/play/system/update_trial.h). The journal stays: the
; player's next launch finds it without a record and removes the files it kept aside.
Type: files; Name: "{app}\.kirari-update-trial"
Type: filesandordirs; Name: "{app}\.kirari-update"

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
// version added is not in this setup's list, nor are the old files an update keeps aside (update_swap.h). The
// package's own list, kirari-files.txt, and the update's journal name them. Read before the uninstaller
// removes them (usUninstall), deleted after [UninstallRun] has run kirari.exe --unregister (usPostUninstall);
// nothing outside these lists goes, then the folders left empty. The player's updates never replace this
// uninstaller: these names (.kirari-old, .kirari-bad, .kirari-update-journal, .kirari-update-trial,
// .kirari-update, kirari-files.txt) and the journal's format must stay readable by every setup already
// installed.
var
  PackageFiles: TArrayOfString;
  KeptFiles: TArrayOfString;

function SafeRelative(Name: String): String;
begin
  Result := Trim(Name);
  StringChangeEx(Result, '/', '\', True);
  if (Pos('..', Result) > 0) or (Pos(':', Result) > 0) or (Copy(Result, 1, 1) = '\') then
    Result := '';
end;

procedure ReadUpdatedFiles();
begin
  if not LoadStringsFromFile(ExpandConstant('{app}\kirari-files.txt'), PackageFiles) then
    SetArrayLength(PackageFiles, 0);
  if not LoadStringsFromFile(ExpandConstant('{app}\.kirari-update-journal'), KeptFiles) then
    SetArrayLength(KeptFiles, 0);
end;

procedure RemoveEmptyFolders(Name: String);
var
  Folder: String;
begin
  Folder := ExtractFileDir(Name);
  while Folder <> '' do
  begin
    RemoveDir(ExpandConstant('{app}\') + Folder);
    Folder := ExtractFileDir(Folder);
  end;
end;

procedure RemoveUpdatedFiles();
var
  I: Integer;
  Name: String;
begin
  for I := 0 to GetArrayLength(PackageFiles) - 1 do
  begin
    Name := SafeRelative(PackageFiles[I]);
    if Name = '' then
      continue;
    DeleteFile(ExpandConstant('{app}\') + Name);
    DeleteFile(ExpandConstant('{app}\') + Name + '.kirari-old');
    DeleteFile(ExpandConstant('{app}\') + Name + '.kirari-bad');
    RemoveEmptyFolders(Name);
  end;
  // "R <path>": an old file kept as <path>.kirari-old, also when the new list no longer has <path>.
  for I := 0 to GetArrayLength(KeptFiles) - 1 do
  begin
    if Copy(KeptFiles[I], 1, 2) <> 'R ' then
      continue;
    Name := SafeRelative(Copy(KeptFiles[I], 3, Length(KeptFiles[I])));
    if Name = '' then
      continue;
    DeleteFile(ExpandConstant('{app}\') + Name + '.kirari-old');
    RemoveEmptyFolders(Name);
  end;
  DeleteFile(ExpandConstant('{app}\.kirari-update-journal'));
  DeleteFile(ExpandConstant('{app}\.kirari-update-trial'));
  DelTree(ExpandConstant('{app}\.kirari-update'), True, True, True);
  RemoveDir(ExpandConstant('{app}'));
end;

// The player's data is not in {app}: settings and logs (%APPDATA%\kirari), kernel verdicts, derived models
// and caches (%LOCALAPPDATA%\kirari), often several GB. Uninstalling says so and offers to remove them; a
// silent uninstall keeps them.
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Roaming, Local: String;
begin
  if CurUninstallStep = usUninstall then
    ReadUpdatedFiles();
  if CurUninstallStep = usPostUninstall then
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
