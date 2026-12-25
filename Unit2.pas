unit Unit2;

interface
uses
  System.SysUtils, System.Types, System.UITypes, System.Classes, System.Variants,
  FMX.Types, FMX.Controls, FMX.Forms, FMX.Graphics, FMX.Dialogs,
  uSkiaCatlingCommando3D;
type
  TForm2 = class(TForm)
    procedure FormCreate(Sender: TObject);
  private
    FPowder3D: TSkiaCatlingCommando3D;
  public
  end;
var
  Form2: TForm2;
implementation
{$R *.fmx}
procedure TForm2.FormCreate(Sender: TObject);
begin
  Caption := 'Skia GPU Catling Commando';
  Width := 1280;
  Height := 760;
  FPowder3D := TSkiaCatlingCommando3D.Create(Self);
  FPowder3D.Parent := Self;
  FPowder3D.Align := TAlignLayout.Client;
  FPowder3D.TargetFPS := 60;
  FPowder3D.Active := True;
end;
end.

