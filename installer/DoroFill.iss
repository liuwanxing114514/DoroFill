#define MyAppName "DoroFill"
#define MyAppVersion "0.6.5"
#define MyAppExeName "DoroFill.exe"

[Setup]
AppId={{CBCA88A8-5CC1-4FAF-A37B-4688A9455AA1}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
DefaultDirName={localappdata}\Programs\DoroFill
DefaultGroupName=DoroFill
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
DisableProgramGroupPage=yes
OutputDir=..\release\m65
OutputBaseFilename=DoroFill-Setup
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
UninstallDisplayIcon={app}\DoroFill.exe
CloseApplications=yes
RestartApplications=no
ShowLanguageDialog=no

[Languages]
Name: "chinesesimplified"; MessagesFile: ".\third_party\ChineseSimplified.isl"

[Files]
Source: "..\build\windows\m65\stage\DoroFill\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\DoroFill"; Filename: "{app}\DoroFill.exe"; WorkingDir: "{app}"
Name: "{autodesktop}\DoroFill"; Filename: "{app}\DoroFill.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[Tasks]
Name: "desktopicon"; Description: "创建桌面快捷方式"; GroupDescription: "快捷方式："; Flags: unchecked

[Run]
Filename: "{app}\DoroFill.exe"; Description: "启动 DoroFill"; Flags: nowait postinstall skipifsilent

[Code]
var
  DeleteUserData: Boolean;

function SafeChild(const Child: String): Boolean;
var
  RootPath, ChildPath: String;
begin
  RootPath := AddBackslash(ExpandConstant('{app}'));
  ChildPath := AddBackslash(ExpandConstant('{app}\' + Child));
  Result := (Pos(Uppercase(RootPath), Uppercase(ChildPath)) = 1) and
            FileExists(ExpandConstant('{app}\.dorofill-install-root'));
end;

function InitializeUninstall(): Boolean;
begin
  if UninstallSilent then
    DeleteUserData := False
  else
    DeleteUserData := MsgBox(
      '默认保留用户角色、模型、设置、输出和日志。' + #13#10 +
      '是否明确删除所有 DoroFill 用户数据？',
      mbConfirmation, MB_YESNO) = IDYES;
  Result := True;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if (CurUninstallStep = usUninstall) and DeleteUserData then
  begin
    if SafeChild('characters\installed') then DelTree(ExpandConstant('{app}\characters\installed'), True, True, True);
    if SafeChild('models') then DelTree(ExpandConstant('{app}\models'), True, True, True);
    if SafeChild('packages') then DelTree(ExpandConstant('{app}\packages'), True, True, True);
    if SafeChild('state') then DelTree(ExpandConstant('{app}\state'), True, True, True);
    if SafeChild('logs') then DelTree(ExpandConstant('{app}\logs'), True, True, True);
    if SafeChild('outputs') then DelTree(ExpandConstant('{app}\outputs'), True, True, True);
  end;
end;
