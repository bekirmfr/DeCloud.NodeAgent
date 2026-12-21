# syntax=docker/dockerfile:1
# ============================================
# Simulated DeCloud node (TEST ONLY, never shipped)
#
# Runs the real NodeAgent code with the VM, host-network and shell layers
# replaced by in-memory fakes (see SimAgentHost.cs). Used by the local test
# stack in DeCloud.Orchestrator/dev.
#
# DeCloud.Shared is a sibling repository. The project files reference it as
# ../../../Decloud.Shared, so the image recreates that layout and Shared comes
# in through a named build context. Build from the NodeAgent repo root:
#
#   docker build -f tests/DeCloud.NodeAgent.SimHost/Dockerfile \
#     --build-context shared=../Decloud.Shared -t decloud-simnode .
# ============================================

FROM mcr.microsoft.com/dotnet/sdk:8.0 AS build
ENV DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1
WORKDIR /src

COPY --from=shared . Decloud.Shared/
RUN rm -rf Decloud.Shared/bin Decloud.Shared/obj Decloud.Shared/.git

COPY src/ DeCloud.NodeAgent/src/
COPY tests/DeCloud.NodeAgent.SimHost/ DeCloud.NodeAgent/tests/DeCloud.NodeAgent.SimHost/
RUN dotnet publish DeCloud.NodeAgent/tests/DeCloud.NodeAgent.SimHost/DeCloud.NodeAgent.SimHost.csproj \
      -c Release -o /app --no-self-contained

# ============================================
# Runtime
#
# Runs as root inside the container because the agent writes to fixed
# system paths (/etc/decloud, /var/lib/decloud, /etc/machine-id). The
# container gets no extra capabilities, no devices and no host mounts, and
# the simulated layer refuses every host command, so root here cannot reach
# the machine running the stack.
# ============================================
FROM mcr.microsoft.com/dotnet/aspnet:8.0
ENV DOTNET_CLI_TELEMETRY_OPTOUT=1
WORKDIR /app
COPY --from=build /app .
EXPOSE 5100
ENTRYPOINT ["dotnet", "DeCloud.NodeAgent.SimHost.dll"]
