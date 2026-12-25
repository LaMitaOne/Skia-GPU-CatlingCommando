program Project2;

uses
  System.StartUpCopy,
  FMX.Forms,
  FMX.Skia,
  Unit2 in 'Unit2.pas' {Form2},
  uSkiaCatlingCommando3DShaders in 'uSkiaCatlingCommando3DShaders.pas',
  uSkiaCatlingCommando3D in 'uSkiaCatlingCommando3D.pas',
  uSkiaCatlingCommandoGame in 'uSkiaCatlingCommandoGame.pas';

{$R *.res}

begin
  GlobalUseSkia := True;
  Application.Initialize;
  Application.CreateForm(TForm2, Form2);
  Application.Run;
end.
