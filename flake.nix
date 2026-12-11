{
  description = "Pinned Gufo source-extension package for GLM-5.3 Flash";
  inputs.gufo.url = "github:franzmoca/gufo/2768fa7e7784c66fd1461ab0daae293b26f8114b";
  outputs = { self, gufo }: {
    packages.x86_64-linux.default = gufo.packages.x86_64-linux.default.override {
      extensions = [ self.outPath ];
    };
    lib.x86_64-linux.mkServe = args: gufo.lib.mkGufoServe (args // {
      system = "x86_64-linux";
      gufo = self.packages.x86_64-linux.default;
    });
  };
}
