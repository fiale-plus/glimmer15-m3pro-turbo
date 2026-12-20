#import <Foundation/Foundation.h>
#include "engine.h"
#include "model.h"
#include "prefix_cache.h"
#include "scheduler.h"
#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <fcntl.h>
#include <iostream>
#include <mach/mach.h>
#include <netinet/tcp.h>
#include <numeric>
#include <random>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;
namespace {
using namespace glimmer;
using Clock = std::chrono::steady_clock;
constexpr double mib=1024.*1024.;
NSString* const model_id=@"muse-glimmer-1.5-30b-int4";
constexpr size_t max_header=16384, max_body=4u<<20;
struct ClientError : std::runtime_error { using std::runtime_error::runtime_error; };
struct Disconnected : std::runtime_error { Disconnected() : std::runtime_error("connection closed") {} };
struct Fd {
    int value=-1;
    explicit Fd(int fd) : value(fd) {}
    ~Fd() { if (value>=0) close(value); }
    Fd(const Fd&)=delete;
};
void cloexec(int fd) {
    if (fcntl(fd,F_SETFD,FD_CLOEXEC)<0) throw std::runtime_error("fcntl FD_CLOEXEC failed");
}
void send_all(int fd, std::string_view bytes) {
    while (!bytes.empty()) {
        ssize_t n=send(fd,bytes.data(),bytes.size(),0);
        if (n<0 && errno==EINTR) continue;
        if (n<=0) throw Disconnected();
        bytes.remove_prefix(size_t(n));
    }
}
NSString* ns(std::string_view s) {
    return [[NSString alloc] initWithBytes:s.data() length:s.size() encoding:NSUTF8StringEncoding];
}
std::string str(NSString* s) {
    NSData* d=[s dataUsingEncoding:NSUTF8StringEncoding];
    return d.length ? std::string(static_cast<const char*>(d.bytes),d.length) : std::string{};
}
std::string json(id obj) {
    NSData* data=[NSJSONSerialization dataWithJSONObject:obj options:NSJSONWritingFragmentsAllowed error:nil];
    if (!data) throw std::runtime_error("cannot encode JSON");
    return std::string(static_cast<const char*>(data.bytes),data.length);
}
NSDictionary* object(std::string_view s) {
    NSData* data=[NSData dataWithBytes:s.data() length:s.size()];
    id result=[NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
    if (![result isKindOfClass:NSDictionary.class]) throw ClientError("expected a JSON object");
    return result;
}
std::string_view trim(std::string_view s) {
    auto begin=s.find_first_not_of(" \t"), end=s.find_last_not_of(" \t");
    return begin==s.npos ? std::string_view{} : s.substr(begin,end+1-begin);
}
std::string lower(std::string_view value) {
    std::string out(value);
    for (auto& c:out) if (c>='A' && c<='Z') c=char(c-'A'+'a');
    return out;
}
unsigned integer(std::string_view value) {
    unsigned n=0;
    auto [p,e]=std::from_chars(value.data(),value.data()+value.size(),n);
    if (e!=std::errc{} || p!=value.data()+value.size()) throw ClientError("invalid unsigned integer");
    return n;
}
struct Request { std::string method, path, body; bool cache_off=false; };
Request read_request(int fd) {
    std::string data;
    char buf[8192];
    const auto more=[&](size_t limit) {
        ssize_t count;
        do { count=recv(fd,buf,std::min(limit,sizeof(buf)),0); } while (count<0 && errno==EINTR);
        if (count<=0) throw Disconnected();
        data.append(buf,size_t(count));
    };
    size_t end;
    while ((end=data.find("\r\n\r\n"))==data.npos) {
        if (data.size()>=max_header) throw ClientError("HTTP header too large");
        more(max_header-data.size());
    }
    std::string_view h(data.data(),end);
    auto at=h.find("\r\n");
    auto start=h.substr(0,at);
    auto a=start.find(' '), b=start.rfind(' ');
    if (a==b || b==start.npos || (start.substr(b+1)!="HTTP/1.1" && start.substr(b+1)!="HTTP/1.0"))
        throw ClientError("invalid HTTP request line");
    Request r{std::string(start.substr(0,a)),std::string(start.substr(a+1,b-a-1)),{}};
    size_t body=0;
    bool length_seen=false;
    while (at!=h.npos) {
        h.remove_prefix(at+2); at=h.find("\r\n");
        auto line=h.substr(0,at);
        auto colon=line.find(':');
        if (colon==line.npos) throw ClientError("invalid HTTP header");
        auto name=lower(line.substr(0,colon));
        auto value=trim(line.substr(colon+1));
        if (name=="transfer-encoding") throw ClientError("chunked requests are not supported");
        if (name=="content-length") {
            if (length_seen) throw ClientError("duplicate content length");
            length_seen=true; body=integer(value);
            if (body>max_body) throw ClientError("HTTP body too large");
        }
        if (name=="x-glimmer-cache") r.cache_off=lower(value)=="off";
    }
    if (r.method=="POST" && !length_seen) throw ClientError("Content-Length required");
    size_t body_at=end+4;
    while (data.size()<body_at+body) more(body_at+body-data.size());
    r.body=data.substr(body_at,body);
    return r;
}
void response(int fd, std::string_view status, std::string_view type, std::string_view body) {
    send_all(fd,"HTTP/1.1 "+std::string(status)+"\r\nConnection: close\r\nContent-Type: "+std::string(type)+
                "\r\nContent-Length: "+std::to_string(body.size())+"\r\n\r\n");
    send_all(fd,body);
}
void reply(int fd, id obj, std::string_view status="200 OK") { response(fd,status,"application/json",json(obj)); }
void event(int fd, id obj) { send_all(fd,"data: "+json(obj)+"\n\n"); }

class Helper {
    pid_t pid_=-1;
    int fd_=-1;
    std::string pending_;
public:
    Helper(const std::string& model, const std::string& python, const std::string& script) {
        int sockets[2];
        if (socketpair(AF_UNIX,SOCK_STREAM,0,sockets)) throw std::runtime_error("cannot create helper socketpair");
        Fd parent(sockets[0]), child(sockets[1]);
        cloexec(parent.value); cloexec(child.value);
        timeval timeout{30,0};
        setsockopt(parent.value,SOL_SOCKET,SO_RCVTIMEO,&timeout,sizeof(timeout));
        setsockopt(parent.value,SOL_SOCKET,SO_SNDTIMEO,&timeout,sizeof(timeout));
        posix_spawn_file_actions_t actions;
        int e=posix_spawn_file_actions_init(&actions);
        if (e) throw std::runtime_error("cannot initialize helper spawn actions");
        e=posix_spawn_file_actions_adddup2(&actions,child.value,STDIN_FILENO);
        if (!e) e=posix_spawn_file_actions_adddup2(&actions,child.value,STDOUT_FILENO);
        const auto arg=[](const std::string& s){return const_cast<char*>(s.c_str());};
        char* argv[]={arg(python),arg(script),const_cast<char*>("--model"),arg(model),nullptr};
        if (!e) e=posix_spawnp(&pid_,python.empty()?script.c_str():python.c_str(),&actions,nullptr,argv+python.empty(),environ);
        posix_spawn_file_actions_destroy(&actions);
        if (e) throw std::runtime_error("cannot spawn tokenizer helper: "+std::string(strerror(e)));
        fd_=parent.value; parent.value=-1;
    }
    ~Helper() {
        close(fd_);
        kill(pid_,SIGTERM);
        while (waitpid(pid_,nullptr,0)<0 && errno==EINTR) {}
    }
    NSDictionary* call(NSDictionary* input) {
        try { send_all(fd_,json(input)+"\n"); }
        catch (const Disconnected&) { throw std::runtime_error("tokenizer helper disconnected"); }
        size_t end;
        while ((end=pending_.find('\n'))==pending_.npos) {
            char data[16384];
            ssize_t n=recv(fd_,data,sizeof(data),0);
            if (n<0 && errno==EINTR) continue;
            if (n<=0 || pending_.size()>32u*1024*1024) throw std::runtime_error("tokenizer helper response failed");
            pending_.append(data,size_t(n));
        }
        auto output=object(std::string_view(pending_).substr(0,end));
        pending_.erase(0,end+1);
        if (![output[@"ok"] boolValue]) throw ClientError("tokenizer helper: "+str(output[@"error"]));
        return output;
    }
};

struct Config {
    std::string model;
    std::string assistant;
    std::string script=GLIMMER_CHAT_HELPER, python;
    unsigned port=8080, ctx=32768, k=0;
    KVMode mode=KVMode::q4_qat;
    PrefixCacheConfig cache;
};
Config config(int argc, char** argv) {
    Config c;
    const char* home = std::getenv("HOME");
    std::string base = std::string(home ? home : ".") + "/Models/";
    c.model = base + "muse-glimmer-1.5-int4";
    c.assistant = base + "muse-glimmer-1.5-int4-assistant";
    bool spec=true;
    for (int i=1;i<argc;++i) {
        std::string_view flag=argv[i];
        if (flag=="--help") {
            std::cout << "glimmer15_server [--host 127.0.0.1] [--port 8080] [--ctx 32768]\n"
                         "  [--model DIR] [--assistant DIR] [--spec-mode none|dflash] [--draft-k 7|15|adaptive]\n"
                         "  [--kv-mode fp16|q4_qat] [--prefix-cache-dir DIR] [--prefix-min-tokens N]\n"
                         "  [--prefix-max-gb GiB] [--prefix-ram-mib MiB] [--chat-helper FILE] [--python BIN]\n";
            std::exit(0);
        }
        if (++i==argc) throw ClientError("missing argument for "+std::string(flag));
        std::string_view value=argv[i];
        if (flag=="--host") {
            if (value!="127.0.0.1") throw ClientError("--host must be 127.0.0.1");
        } else if (flag=="--port") c.port=integer(value);
        else if (flag=="--ctx") c.ctx=integer(value);
        else if (flag=="--model") c.model=value;
        else if (flag=="--assistant") c.assistant=value;
        else if (flag=="--chat-helper") c.script=value;
        else if (flag=="--python") c.python=value;
        else if (flag=="--kv-mode") c.mode=parse_kv_mode(value);
        else if (flag=="--prefix-cache-dir") c.cache.directory=value;
        else if (flag=="--prefix-min-tokens") c.cache.min_tokens=integer(value);
        else if (flag=="--prefix-max-gb") {
            double n=0;
            auto [p,e]=std::from_chars(value.data(),value.data()+value.size(),n);
            if (e!=std::errc{} || p!=value.data()+value.size() || !std::isfinite(n) || n<0 || n>1048576)
                throw ClientError("invalid --prefix-max-gb");
            c.cache.disk_bytes=size_t(n*(1ull<<30));
        } else if (flag=="--prefix-ram-mib") c.cache.ram_bytes=size_t(integer(value))<<20;
        else if (flag=="--spec-mode") {
            if (value!="none" && value!="dflash") throw ClientError("expected --spec-mode none|dflash");
            spec=value=="dflash";
        } else if (flag=="--draft-k") {
            if (value!="adaptive" && value!="7" && value!="15") throw ClientError("expected --draft-k 7|15|adaptive");
            c.k=value=="adaptive" ? 0 : integer(value);
        } else throw ClientError("unknown option: "+std::string(flag));
    }
    if (!c.port || c.port>65535 || !c.ctx || c.ctx>1048576) throw ClientError("invalid --port or --ctx");
    if (!spec) c.assistant.clear();
    return c;
}

double rss() {
    task_vm_info_data_t info{};
    mach_msg_type_number_t count=TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(),TASK_VM_INFO,reinterpret_cast<task_info_t>(&info),&count)!=KERN_SUCCESS) return 0;
    return info.resident_size/mib;
}
double milliseconds(Clock::time_point start) { return std::chrono::duration<double,std::milli>(Clock::now()-start).count(); }
bool boolean(id x, bool fallback, const char* field) {
    if (!x) return fallback;
    if (CFGetTypeID((__bridge CFTypeRef)x)!=CFBooleanGetTypeID()) throw ClientError(std::string(field)+" must be a boolean");
    return [x boolValue];
}
double number(id x, double def, double min, double max, const char* field, bool integral=false) {
    if (!x) return def;
    if (![x isKindOfClass:NSNumber.class] || CFGetTypeID((__bridge CFTypeRef)x)==CFBooleanGetTypeID())
        throw ClientError(std::string(field)+" must be a number");
    double n=[x doubleValue];
    if (!std::isfinite(n) || n<min || n>max || (integral && n!=std::floor(n))) throw ClientError(std::string("invalid ")+field);
    return n;
}
struct Options {
    bool stream, usage, cache;
    unsigned max_tokens, top_k;
    double temperature, top_p;
    std::vector<std::string> stop;
    Options(NSDictionary* req, bool off, unsigned ctx) : stream(boolean(req[@"stream"],false,"stream")),
        usage(false), cache(!off && boolean(req[@"cache_prompt"],true,"cache_prompt")),
        max_tokens(unsigned(number(req[@"max_tokens"],256,0,ctx,"max_tokens",true))),
        top_k(unsigned(number(req[@"top_k"],40,0,vocab,"top_k",true))),
        temperature(number(req[@"temperature"],0,0,100,"temperature")), top_p(number(req[@"top_p"],1,1e-9,1,"top_p")) {
        if (id x=req[@"stream_options"]) {
            if (![x isKindOfClass:NSDictionary.class]) throw ClientError("stream_options must be an object");
            usage=boolean(x[@"include_usage"],false,"include_usage");
        }
        if (id x=req[@"stop"]; x && x!=NSNull.null) {
            if ([x isKindOfClass:NSString.class]) x=@[x];
            if (![x isKindOfClass:NSArray.class] || [x count]>4) throw ClientError("stop must be a string or up to four strings");
            for (id item in x) {
                if (![item isKindOfClass:NSString.class] || ![item length] || [item length]>1024) throw ClientError("invalid stop string");
                stop.push_back(str(item));
            }
        }
    }
};
struct Metrics {
    uint64_t rounds=0, accepted=0, steps=0;
    std::array<uint64_t,16> survival{};
    double decode_ms=0, ttft_ms=0, restore_ms=0;
    unsigned reused=0;
};
class Server {
    Config cfg_;
    Helper helper_;
    Engine engine_;
    PrefixCache cache_;
    Metrics metrics_;
    std::mt19937_64 random_{std::random_device{}()};
    uint64_t requests_=0;

    bool eos(uint32_t t) const { return t==engine_.eos() || t==200001 || t==200008; }
    uint32_t pick(const Options& o) {
        if (!o.temperature) return engine_.pending_anchor().value();
        auto logits=engine_.next_logits();
        std::vector<uint32_t> ids(logits.size());
        std::iota(ids.begin(),ids.end(),0);
        auto k=o.top_k ? std::min<size_t>(o.top_k,ids.size()) : ids.size();
        std::partial_sort(ids.begin(),ids.begin()+k,ids.end(),[&](auto a,auto b){return logits[a]>logits[b] || (logits[a]==logits[b] && a<b);});
        std::vector<double> weights(k);
        double sum=0;
        for (size_t i=0;i<k;++i) { weights[i]=std::exp((double(logits[ids[i]])-logits[ids[0]])/o.temperature); sum+=weights[i]; }
        double mass=0;
        size_t n=0;
        do { mass+=weights[n++]; } while (n<k && mass<sum*o.top_p);
        return ids[std::discrete_distribution<size_t>(weights.begin(),weights.begin()+n)(random_)];
    }
    std::vector<uint32_t> prompt(NSDictionary* req, bool chat) {
        id ids;
        if (chat) {
            id messages=req[@"messages"], tools=req[@"tools"] ?: NSNull.null, effort=req[@"reasoning_effort"] ?: @"high";
            if (![messages isKindOfClass:NSArray.class] || ![messages count]) throw ClientError("messages must be a nonempty array");
            if (tools!=NSNull.null && ![tools isKindOfClass:NSArray.class]) throw ClientError("tools must be an array");
            if (![@[@"low",@"medium",@"high",@"xhigh"] containsObject:effort]) throw ClientError("invalid reasoning_effort");
            ids=helper_.call(@{@"op":@"render_encode",@"messages":messages,@"tools":tools,@"reasoning_effort":effort,
                               @"add_generation_prompt":@YES})[@"ids"];
        } else {
            id text=req[@"prompt"];
            if ([text isKindOfClass:NSString.class]) ids=helper_.call(@{@"op":@"encode",@"text":text})[@"ids"];
            else ids=text;
        }
        if (![ids isKindOfClass:NSArray.class] || ![ids count] || [ids count]>cfg_.ctx) throw ClientError("empty or oversized prompt");
        std::vector<uint32_t> result;
        for (id t in ids) result.push_back(uint32_t(number(t,0,0,vocab-1,"token ID",true)));
        return result;
    }
    std::string decode(NSArray* ids, bool chat) {
        return str(helper_.call(@{@"op":@"decode",@"ids":ids,@"skip_special_tokens":@(!chat)})[@"text"]);
    }
    NSDictionary* parsed(std::string_view text, id tools, bool partial, bool chat) {
        if (!chat) return @{@"content":ns(text),@"reasoning_content":@"",@"tool_calls":@[]};
        return helper_.call(@{@"op":@"parse_assistant",@"raw_text":ns(text),@"tools":tools,@"partial":@(partial)});
    }
    void generate(int fd, const Request& r, bool chat, bool& started) {
        auto begin=Clock::now();
        auto req=object(r.body);
        Options o(req,r.cache_off,cfg_.ctx);
        auto tokens=prompt(req,chat);
        auto available=cfg_.ctx-tokens.size()+1; // first token is a prediction, not stored yet
        unsigned budget=unsigned(std::min<size_t>(o.max_tokens,available));
        PrefixMatch match;
        auto restore_begin=Clock::now();
        if (o.cache) match=cache_.reuse(engine_,tokens); else engine_.reset();
        double restore_ms=match.source==PrefixSource::ssd || match.source==PrefixSource::ram ? milliseconds(restore_begin) : 0;
        auto delta=std::span(tokens).subspan(match.length);
        if (!delta.empty()) engine_.prefill(delta);
        const auto first=budget ? pick(o) : 0;
        metrics_.ttft_ms=milliseconds(begin); metrics_.reused=match.length; metrics_.restore_ms=restore_ms;
        auto ordinal=++requests_;
        auto request_id=ns(std::string(chat?"chatcmpl-":"cmpl-")+std::to_string(ordinal));
        auto created=@(int64_t(NSDate.date.timeIntervalSince1970));
        auto base=^NSMutableDictionary*(BOOL chunk) {
            return [@{@"id":request_id,@"object":chat ? (chunk ? @"chat.completion.chunk" : @"chat.completion") : @"text_completion",
                      @"created":created,@"model":model_id} mutableCopy];
        };
        auto emit=[&](NSDictionary* d, id finish) {
            auto frame=base(YES);
            frame[@"choices"]=@[@{@"index":@0, (chat ? @"delta" : @"text"):(chat ? (id)d : (d[@"content"] ?: @"")),@"finish_reason":finish}];
            if (o.usage) frame[@"usage"]=NSNull.null;
            event(fd,frame);
        };
        if (o.stream) {
            started=true;
            send_all(fd,"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
            emit(chat ? @{@"role":@"assistant"} : @{}, NSNull.null);
        }
        if (o.cache && !delta.empty()) cache_.save(engine_);
        NSMutableArray* generated=[NSMutableArray array];
        unsigned produced=0;
        bool stopped=false, stopped_text=false;
        std::string raw;
        size_t seen_tools=0;
        auto identify_call=[&](NSDictionary* source,size_t index) {
            NSMutableDictionary* call=[source mutableCopy];
            call[@"id"]=ns("call_"+std::to_string(ordinal)+"_"+std::to_string(index));
            return call;
        };
        std::string sent_content, sent_reasoning;
        id tools=req[@"tools"] ?: NSNull.null;
        auto update=[&](bool final, bool refresh) {
            if (refresh) raw=decode(generated,chat);
            size_t end=raw.size();
            for (const auto& stop:o.stop) {
                auto pos=raw.find(stop);
                if (pos!=raw.npos) { end=std::min(end,pos); stopped=stopped_text=true; }
                else if (!final) {
                    for (size_t n=std::min(stop.size()-1,raw.size()); n; --n)
                        if (std::string_view(raw).ends_with(std::string_view(stop).substr(0,n))) { end=std::min(end,raw.size()-n); break; }
                }
            }
            auto p=parsed(std::string_view(raw).substr(0,end),tools,!final && !stopped,chat);
            if (o.stream) {
                auto d=[NSMutableDictionary dictionary];
                auto text_delta=[&](NSString* key,std::string& previous) {
                    auto text=str(p[key]);
                    if (!final && !chat) while (text.ends_with("\xef\xbf\xbd")) text.resize(text.size()-3);
                    if (text.starts_with(previous) && text.size()>previous.size()) {
                        d[key]=ns(std::string_view(text).substr(previous.size())); previous=std::move(text);
                    }
                };
                if (chat) text_delta(@"reasoning_content",sent_reasoning);
                text_delta(@"content",sent_content);
                NSArray* calls=p[@"tool_calls"];
                NSMutableArray* new_calls=[NSMutableArray array];
                while (seen_tools<calls.count) {
                    auto call=identify_call(calls[seen_tools],seen_tools);
                    call[@"index"]=@(seen_tools++);
                    [new_calls addObject:call];
                }
                if (new_calls.count) d[@"tool_calls"]=new_calls;
                if (d.count) emit(d,NSNull.null);
            }
            return p;
        };
        auto append=[&](uint32_t token) {
            ++produced;
            if (eos(token)) stopped=true; else [generated addObject:@(token)];
            if (!o.stop.empty() && !stopped) update(false,true);
        };
        if (budget) append(first);
        if (o.stream && o.stop.empty() && generated.count) update(false,true);
        WidthController controller;
        Metrics measured;
        uint32_t anchor=first;
        while (produced<budget && !stopped) @autoreleasepool {
            auto start=Clock::now();
            std::vector<uint32_t> out;
            if (!cfg_.assistant.empty() && !o.temperature) {
                unsigned width=cfg_.k ? cfg_.k+1 : controller.choose();
                unsigned k=unsigned(std::min<size_t>(width,cfg_.ctx-engine_.seq_len()))-1;
                std::vector<uint32_t> proposal;
                if (k) proposal=engine_.draft_block(anchor,k).tokens;
                auto v=engine_.verify(anchor,proposal,budget-produced);
                out=std::move(v.emitted);
                if (k) {
                    ++measured.rounds; measured.accepted+=v.accepted;
                    for (unsigned i=0;i<v.accepted;++i) ++measured.survival[i];
                    if (!cfg_.k && k+1==width) controller.observe(unsigned(out.size()),milliseconds(start));
                }
            } else {
                engine_.decode_step(anchor);
                out.push_back(pick(o));
            }
            measured.decode_ms+=milliseconds(start);
            for (auto token:out) {
                ++measured.steps;
                append(token); anchor=token;
                if (stopped) break;
            }
            if (o.stream && o.stop.empty()) update(false,true);
        }
        auto result=update(true,true);
        if (stopped_text || !o.cache) engine_.reset();
        measured.ttft_ms=metrics_.ttft_ms; measured.reused=metrics_.reused; measured.restore_ms=metrics_.restore_ms;
        metrics_=measured;
        NSArray* calls=result[@"tool_calls"];
        NSString* finish=[calls count] ? @"tool_calls" : stopped ? @"stop" : @"length";
        auto usage=@{@"prompt_tokens":@(tokens.size()),@"completion_tokens":@(produced),@"total_tokens":@(tokens.size()+produced),
                     @"prompt_tokens_details":@{@"cached_tokens":@(match.length)}};
        if (o.stream) {
            emit(@{},finish);
            if (o.usage) { auto frame=base(YES); frame[@"choices"]=@[]; frame[@"usage"]=usage; event(fd,frame); }
            send_all(fd,"data: [DONE]\n\n");
        } else {
            auto frame=base(NO);
            NSMutableDictionary* choice=[@{@"index":@0,@"finish_reason":finish} mutableCopy];
            if (chat) {
                NSMutableDictionary* message=[@{@"role":@"assistant",@"content":result[@"content"]} mutableCopy];
                if ([result[@"reasoning_content"] length]) message[@"reasoning_content"]=result[@"reasoning_content"];
                if (calls.count) {
                    auto identified=[NSMutableArray arrayWithCapacity:calls.count];
                    for (size_t i=0;i<calls.count;++i) [identified addObject:identify_call(calls[i],i)];
                    message[@"tool_calls"]=identified;
                    if (![message[@"content"] length]) message[@"content"]=NSNull.null;
                }
                choice[@"message"]=message;
            } else choice[@"text"]=result[@"content"];
            frame[@"choices"]=@[choice]; frame[@"usage"]=usage;
            started=true; reply(fd,frame);
        }
    }
public:
    explicit Server(Config c) : cfg_(std::move(c)),helper_(cfg_.model,cfg_.python,cfg_.script),
        engine_(cfg_.model,cfg_.ctx,cfg_.assistant,cfg_.mode,true),
        cache_(cfg_.cache,prefix_fingerprint(cfg_.model,cfg_.assistant,cfg_.mode)) { helper_.call(@{@"op":@"ping"}); }
    void handle(int fd) {
        bool response_started=false;
        try {
            auto r=read_request(fd);
            if (r.method=="GET" && r.path=="/health") {
                reply(fd,@{@"status":@"ok",@"model":model_id,@"kv_mode":@(kv_mode_name(cfg_.mode)),
                           @"spec_mode":cfg_.assistant.empty()?@"none":@"dflash",@"rss_mib":@(rss()),
                           @"metal_allocated_mib":@(engine_.metal_allocated_bytes()/mib),@"prefix_cache_hits":@(cache_.hits())});
            } else if (r.method=="GET" && r.path=="/v1/models") {
                reply(fd,@{@"object":@"list",@"data":@[@{@"object":@"model",@"id":model_id,@"owned_by":@"local",@"created":@0}]});
            } else if (r.method=="GET" && r.path=="/metrics") {
                std::string text;
                auto metric=[&](std::string name,double value){text+="glimmer_"+name+" "+std::to_string(value)+"\n";};
                metric("prefix_cache_hits_total",cache_.hits()); metric("prefix_cache_restores_total",cache_.restores());
                metric("prefix_reused_tokens",metrics_.reused); metric("prefix_restore_ms",metrics_.restore_ms);
                metric("ttft_ms",metrics_.ttft_ms); metric("rss_mib",rss());
                metric("metal_allocated_mib",engine_.metal_allocated_bytes()/mib);
                metric("decode_tok_s",metrics_.decode_ms ? 1000*metrics_.steps/metrics_.decode_ms : 0);
                metric("tau_draft",metrics_.rounds ? double(metrics_.accepted)/metrics_.rounds : 0);
                for (unsigned i=0;i<=(cfg_.k ? cfg_.k : 15);++i)
                    metric("S_"+std::to_string(i),metrics_.rounds ? double(metrics_.survival[i])/metrics_.rounds : 0);
                response(fd,"200 OK","text/plain; version=0.0.4",text);
            } else if (r.method=="POST" && (r.path=="/v1/chat/completions" || r.path=="/v1/completions")) {
                generate(fd,r,r.path=="/v1/chat/completions",response_started);
            } else reply(fd,@{@"error":@{@"message":@"not found"}},"404 Not Found");
        } catch (const Disconnected&) {
            // Client cancellation: committed state is always a prefix, but cache-off must not leave live state.
            engine_.reset();
        } catch (const std::exception& e) {
            bool client=dynamic_cast<const ClientError*>(&e)!=nullptr;
            if (!client || response_started) engine_.reset();
            auto error=@{@"error":@{@"message":@(e.what()),@"type":client?@"invalid_request_error":@"server_error"}};
            try {
                if (!response_started) reply(fd,error,client?"400 Bad Request":"500 Internal Server Error");
                else { event(fd,error); send_all(fd,"data: [DONE]\n\n"); }
            } catch (const Disconnected&) {}
        }
    }
};
}

int main(int argc,char** argv) {
    @autoreleasepool {
        try {
            signal(SIGPIPE,SIG_IGN);
            auto cfg=config(argc,argv);
            Fd listener(socket(AF_INET,SOCK_STREAM,0));
            if (listener.value<0) throw std::runtime_error("cannot create HTTP listener");
            cloexec(listener.value);
            int yes=1;
            setsockopt(listener.value,SOL_SOCKET,SO_REUSEADDR,&yes,sizeof(yes));
            sockaddr_in address{};
            address.sin_family=AF_INET; address.sin_port=htons(cfg.port); address.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
            if (bind(listener.value,reinterpret_cast<sockaddr*>(&address),sizeof(address)) || listen(listener.value,16))
                throw std::runtime_error("cannot listen on loopback: "+std::string(strerror(errno)));
            auto port=cfg.port;
            Server server(std::move(cfg));
            std::cerr << "glimmer15_server listening on 127.0.0.1:" << port << '\n';
            for (;;) @autoreleasepool {
                Fd client(accept(listener.value,nullptr,nullptr));
                if (client.value<0 && errno==EINTR) continue;
                if (client.value<0) throw std::runtime_error("accept failed");
                timeval timeout{15,0};
                setsockopt(client.value,IPPROTO_TCP,TCP_NODELAY,&yes,sizeof(yes));
                setsockopt(client.value,SOL_SOCKET,SO_RCVTIMEO,&timeout,sizeof(timeout));
                setsockopt(client.value,SOL_SOCKET,SO_SNDTIMEO,&timeout,sizeof(timeout));
                server.handle(client.value);
            }
        } catch (const std::exception& e) { std::cerr << "glimmer15_server: " << e.what() << '\n'; return 1; }
    }
}
