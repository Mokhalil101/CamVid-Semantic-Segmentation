using System;
using System.Diagnostics;
using System.IO;
class CamVisionLauncher {
    static int Main() {
        string dir = AppDomain.CurrentDomain.BaseDirectory;
        string bat = Path.Combine(dir, "start.bat");
        if (!File.Exists(bat)) {
            Console.WriteLine("start.bat not found next to CAMVISION.exe");
            Console.ReadKey(); return 1;
        }
        var p = new ProcessStartInfo("cmd.exe", "/c \"" + bat + "\"") { WorkingDirectory = dir, UseShellExecute = true };
        Process.Start(p);
        return 0;
    }
}
